"""Headless Google Colab GPU runner using google-colab-cli (no interactive browser needed once authed)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import uuid
from pathlib import Path

from course_pipeline.drive_sync import extract_folder_id

REPO_URL = "https://github.com/timsurrealedu/course-colab-pipeline.git"
DEFAULT_TOKEN_PATH = Path.home() / ".config" / "course-colab-pipeline" / "gdrive_token.json"


def check_colab_auth(auth_mode: str = "oauth2") -> tuple[bool, str]:
    """Check whether google-colab-cli is installed and non-interactively authenticated."""
    colab_bin = shutil.which("colab")
    if not colab_bin:
        return False, "google-colab-cli is not installed. Run: uv tool install google-colab-cli"

    cmd = [colab_bin]
    if auth_mode == "adc":
        cmd.append("--auth=adc")
    cmd.append("sessions")
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return False, "colab CLI timed out waiting for auth."
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode != 0 or "visit this URL" in combined or "Enter the authorization code" in combined:
        return False, (
            "Colab CLI is not authenticated yet. Authorize once in a browser via `colab whoami` "
            "(or `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
            "https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory` with --auth=adc)."
        )
    return True, combined or "authenticated"


def render_colab_job_script(
    *,
    course_title: str,
    course_slug: str,
    drive_folder_url: str | None = None,
    drive_output_folder_id: str | None = None,
    gdrive_token_json: str | None = None,
    whisper_model: str = "large-v3",
    vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
    synth_backend: str = "auto",
    skip_drive_upload: bool = False,
) -> str:
    """Generate a self-contained Python script to execute on a Colab GPU runtime."""
    folder_id = extract_folder_id(drive_folder_url) if drive_folder_url else ""
    out_folder_id = extract_folder_id(drive_output_folder_id) if drive_output_folder_id else ""
    cfg = {
        "repo_url": REPO_URL,
        "course_title": course_title,
        "course_slug": course_slug,
        "drive_folder_id": folder_id,
        "drive_output_folder_id": out_folder_id,
        "gdrive_token_json": gdrive_token_json or "",
        "whisper_model": whisper_model,
        "vlm_model": vlm_model,
        "synth_backend": synth_backend,
        "skip_drive_upload": skip_drive_upload,
    }
    return f'''import gc, importlib.util, json, os, re, subprocess, sys, tarfile
from dataclasses import asdict
from pathlib import Path

CFG = json.loads({json.dumps(json.dumps(cfg))})

def run(cmd, env=None, timeout=None):
    merged_env = {{**os.environ, **(env or {{}})}}
    subprocess.run(cmd, env=merged_env, timeout=timeout, check=True)

print("[colab_job] Checking/installing missing Python packages...", flush=True)
# Avoid 60s Colab userdata timeout when running headlessly via colab-cli
try:
    import google.colab.userdata as _ud  # type: ignore
    _ud.get = lambda *a, **kw: None
except Exception:
    pass

needed_pkgs = [
    ("faster_whisper", "faster-whisper"),
    ("pptx", "python-pptx"),
    ("cv2", "opencv-python-headless"),
    ("PIL", "pillow"),
    ("bitsandbytes", "bitsandbytes"),
    ("qwen_vl_utils", "qwen-vl-utils"),
    ("gdown", "gdown"),
    ("rapidocr_onnxruntime", "rapidocr-onnxruntime"),
    ("googleapiclient", "google-api-python-client"),
    ("google_auth_oauthlib", "google-auth-oauthlib"),
]
missing = [pip_name for mod, pip_name in needed_pkgs if importlib.util.find_spec(mod) is None]
if missing:
    print("[colab_job] Installing:", missing, flush=True)
    run([sys.executable, "-m", "pip", "install", "--no-input", *missing])

try:
    import transformers as _tf
    _tf_ver = tuple(int(p) for p in _tf.__version__.split(".")[:2])
except Exception:
    _tf_ver = (0, 0)
if _tf_ver < (4, 57):
    print("[colab_job] Upgrading transformers>=4.57.0 for Qwen3-VL...", flush=True)
    run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "--upgrade", "transformers>=4.57.0"])

print("[colab_job] Packages ready. Syncing repo...", flush=True)

repo_dir = Path("/content/course-colab-pipeline")
if repo_dir.is_dir():
    run(["git", "-C", str(repo_dir), "pull", "--ff-only"])
else:
    run(["git", "clone", CFG["repo_url"], str(repo_dir)])
sys.path.insert(0, str(repo_dir / "src"))

from faster_whisper import WhisperModel
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

from course_pipeline.bundle_builder import (
    build_course_bundle,
    build_transcript_window,
    build_vlm_keyframe_prompt,
    find_chapter_context,
    parse_vlm_response,
    vlm_records_to_events,
)
from course_pipeline.drive_sync import download_drive_folder_tree, sync_public_folder
from course_pipeline.metro_export import export_to_metro_guide
from course_pipeline.pptx_extract import extract_pptx_text, render_pptx_to_pngs
from course_pipeline.qa_index import build_course_index
from course_pipeline.synthesizer import build_course_context, synthesize_bundle
from course_pipeline.video_frames import extract_unique_keyframes

work_dir = Path("/content/course_work")
input_dir = work_dir / "input"
out_dir = work_dir / "output"
cache_dir = out_dir / "_cache"
for d in (input_dir, out_dir, cache_dir):
    d.mkdir(parents=True, exist_ok=True)

token_path = None
if CFG["gdrive_token_json"]:
    token_path = work_dir / "gdrive_token.json"
    token_path.write_text(CFG["gdrive_token_json"], encoding="utf-8")

if CFG["drive_folder_id"]:
    print(f"[colab_job] Pulling Drive folder {{CFG['drive_folder_id']}}...", flush=True)
    if token_path:
        pulled = download_drive_folder_tree(CFG["drive_folder_id"], input_dir, token_path=token_path)
        print("Pulled from Drive:", len(pulled), "files", flush=True)
    else:
        sync_public_folder(CFG["drive_folder_id"], input_dir)

slides_data = []
for pptx in sorted(input_dir.rglob("*.pptx")):
    pngs = render_pptx_to_pngs(pptx, cache_dir / "slide_pngs" / pptx.stem)
    for idx, sl in enumerate(extract_pptx_text(pptx)):
        slides_data.append({{
            "source_file": sl.source_file,
            "slide_number": sl.slide_number,
            "title": sl.title,
            "body_lines": sl.body_lines,
            "speaker_notes": sl.speaker_notes,
            "image_path": str(pngs[idx]) if idx < len(pngs) else None,
        }})
print(f"[colab_job] Extracted {{len(slides_data)}} slides.", flush=True)

mp4_files = sorted(input_dir.rglob("*.mp4"))
transcript_segments, keyframes = [], []
if mp4_files:
    import ctypes, glob, site
    for sp in site.getsitepackages():
        for so_pat in ("nvidia/cublas/lib/libcublas*.so*", "nvidia/cudnn/lib/libcudnn*.so*"):
            for so_path in sorted(glob.glob(f"{{sp}}/{{so_pat}}")):
                try:
                    ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass

    print(f"[colab_job] Loading faster-whisper ({{CFG['whisper_model']}}) for {{len(mp4_files)}} videos...", flush=True)
    whisper = None
    asr_pipe = None
    try:
        whisper = WhisperModel(CFG["whisper_model"], device="cuda", compute_type="float16")
        # Probe tiny buffer so missing libcublas.so.12 triggers fallback before the loop
        import numpy as _np
        list(whisper.transcribe(_np.zeros(16000, dtype=_np.float32))[0])
    except Exception as w_exc:
        print(f"[colab_job] faster-whisper CUDA unavailable ({{w_exc}}); falling back to PyTorch Whisper...", flush=True)
        whisper = None
        from transformers import pipeline as hf_pipeline
        asr_pipe = hf_pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-large-v3-turbo",
            torch_dtype=torch.float16,
            device="cuda",
        )

    for mp4 in mp4_files:
        tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{{mp4.parent.name}}_{{mp4.stem}}").strip("_")
        if whisper is not None:
            try:
                raw_segs, _ = whisper.transcribe(str(mp4), vad_filter=True)
            except TypeError:
                import numpy as np
                pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"])
                raw_segs, _ = whisper.transcribe(np.frombuffer(pcm, dtype=np.float32), vad_filter=True)
            for seg in raw_segs:
                if seg.text.strip():
                    transcript_segments.append({{
                        "source_video": mp4.name,
                        "start_sec": round(seg.start, 2),
                        "end_sec": round(seg.end, 2),
                        "text": seg.text.strip(),
                    }})
        else:
            import numpy as np
            pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"])
            audio_arr = np.frombuffer(pcm, dtype=np.float32)
            out = asr_pipe(audio_arr, chunk_length_s=30, batch_size=8, return_timestamps=True)
            for ch in out.get("chunks", []):
                txt = (ch.get("text") or "").strip()
                ts = ch.get("timestamp") or (0.0, 0.0)
                if txt:
                    transcript_segments.append({{
                        "source_video": mp4.name,
                        "start_sec": round(float(ts[0] or 0.0), 2),
                        "end_sec": round(float(ts[1] or ts[0] or 0.0), 2),
                        "text": txt,
                    }})
        kfs = extract_unique_keyframes(mp4, cache_dir / "keyframes" / tag, sample_fps=0.5, diff_threshold=0.045, patch_threshold=0.08, min_gap_sec=8.0)
        keyframes.extend(kfs)
        print(f"Transcribed & keyframed {{mp4.name}}: {{len(kfs)}} keyframes", flush=True)
    del whisper, asr_pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

vlm_records = []
course_context = {{}}
local_qwen_runner = None
if keyframes:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0
    model_id = CFG["vlm_model"]
    if vram_gb < 20 and model_id == "Qwen/Qwen3-VL-8B-Instruct":
        model_id = "Qwen/Qwen3-VL-4B-Instruct"
    print(f"[colab_job] Loading {{model_id}} (GPU VRAM: {{vram_gb:.1f}} GB) for {{len(keyframes)}} keyframes...", flush=True)
    if vram_gb < 20:
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        vlm = AutoModelForImageTextToText.from_pretrained(model_id, quantization_config=bnb_cfg, device_map="auto")
    else:
        vlm = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    compact_vlm = vram_gb < 20
    processor = AutoProcessor.from_pretrained(model_id, min_pixels=128 * 28 * 28, max_pixels=(512 if compact_vlm else 1024) * 28 * 28)
    def local_qwen_runner(prompt_txt, max_toks=2048):
        msgs = [{{"role": "user", "content": [{{"type": "text", "text": prompt_txt}}]}}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[txt], padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out_ids = vlm.generate(**inp, max_new_tokens=max_toks, repetition_penalty=1.15)
        ans = processor.batch_decode(out_ids[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        del inp, out_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return ans

    course_context = build_course_context(
        transcript_segments,
        slides=slides_data,
        backend=CFG["synth_backend"],
        local_runner=local_qwen_runner,
        cache_path=cache_dir / "course_context.json",
    )
    compact_vlm = vram_gb < 20
    max_new_toks = 240 if compact_vlm else 320
    for idx, kf in enumerate(keyframes, start=1):
        ch_ctx = find_chapter_context(course_context, kf.source_video, kf.timestamp_sec)
        if ch_ctx and ch_ctx.get("skip_vlm"):
            continue
        nearby = build_transcript_window(transcript_segments, kf.source_video, kf.timestamp_sec)
        has_prev = bool(kf.prev_image_path and Path(kf.prev_image_path).is_file())
        prompt = build_vlm_keyframe_prompt(
            nearby,
            has_prev=has_prev,
            compact=compact_vlm,
            source_video=kf.source_video,
            timestamp_sec=kf.timestamp_sec,
            chapter_context=ch_ctx,
            box_order="xyxy",
        )
        content = ([{{"type": "image", "image": kf.prev_image_path}}] if has_prev else []) + [{{"type": "image", "image": kf.image_path}}, {{"type": "text", "text": prompt}}]
        messages = [{{"role": "user", "content": content}}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        img_in, vid_in = process_vision_info(messages)
        inputs = processor(text=[text], images=img_in, videos=vid_in, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out_ids = vlm.generate(**inputs, max_new_tokens=max_new_toks, repetition_penalty=1.15)
        answer = processor.batch_decode(out_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        del inputs, out_ids
        parsed = parse_vlm_response(answer, box_order="xyxy")
        vlm_records.append({{"source_video": kf.source_video, "timestamp_sec": kf.timestamp_sec, "image_path": kf.image_path, **parsed}})
        if idx % 10 == 0 or idx == len(keyframes):
            print(f"  VLM progress: {{idx}}/{{len(keyframes)}}", flush=True)

gui_steps, whiteboards = vlm_records_to_events(vlm_records)
bundle = build_course_bundle(CFG["course_title"], CFG["course_slug"], slides_data, transcript_segments, gui_steps, whiteboards, course_context=course_context)
bundle = synthesize_bundle(bundle, course_context, backend=CFG["synth_backend"], local_runner=local_qwen_runner)
(cache_dir / "vlm_results.jsonl").write_text(
    "".join(json.dumps(r, ensure_ascii=False) + "\\n" for r in vlm_records),
    encoding="utf-8",
)
(out_dir / "course_bundle.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
build_course_index(bundle, out_dir / "course_kb.sqlite")
metro_dir = export_to_metro_guide(bundle, out_dir / CFG["course_slug"])

tar_path = work_dir / "output_bundle.tar.gz"
with tarfile.open(tar_path, "w:gz") as tf:
    for rel in ("course_bundle.json", "course_kb.sqlite", CFG["course_slug"], "_cache/course_context.json", "_cache/vlm_results.jsonl"):
        p = out_dir / rel
        if p.exists():
            tf.add(p, arcname=rel)
print("[colab_job] Packed output bundle:", tar_path, flush=True)

if not CFG.get("skip_drive_upload") and token_path and (CFG["drive_output_folder_id"] or CFG["drive_folder_id"]):
    from googleapiclient.http import MediaFileUpload
    from course_pipeline.drive_sync import _build_drive_service, _ensure_drive_folder
    svc = _build_drive_service(token_path=token_path)
    target_out_id = CFG["drive_output_folder_id"] or _ensure_drive_folder(svc, "_metro_export", CFG["drive_folder_id"])
    def upload_dir(local_d: Path, parent_id: str):
        for p in sorted(local_d.iterdir()):
            if p.name == "_cache":
                continue
            if p.is_dir():
                upload_dir(p, _ensure_drive_folder(svc, p.name, parent_id))
            else:
                svc.files().create(body={{"name": p.name, "parents": [parent_id]}}, media_body=MediaFileUpload(str(p), resumable=True), fields="id").execute()
    upload_dir(out_dir, target_out_id)
    print("Uploaded outputs to Drive folder ID:", target_out_id, flush=True)

marks_count = sum(len(x.get("marks") or []) for x in (*gui_steps, *whiteboards))
print("COLAB_DONE", json.dumps({{"slides": len(slides_data), "segments": len(transcript_segments), "keyframes": len(keyframes), "gui_steps": len(gui_steps), "whiteboards": len(whiteboards), "marks_count": marks_count, "metro_dir": str(metro_dir)}}))
'''


def run_on_colab(
    *,
    course_title: str,
    course_slug: str,
    drive_folder_url: str,
    drive_output_folder_id: str | None = None,
    gpu: str = "L4",
    auth_mode: str = "oauth2",
    token_path: str | Path = DEFAULT_TOKEN_PATH,
    capture_output: bool = False,
    synth_backend: str = "auto",
    local_out_dir: str | Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Provision a Colab GPU VM via google-colab-cli, execute the multimodal pipeline, and tear down."""
    ok, msg = check_colab_auth(auth_mode=auth_mode)
    if not ok:
        raise RuntimeError(msg)

    tok_json = Path(token_path).read_text(encoding="utf-8") if Path(token_path).is_file() else None
    script_src = render_colab_job_script(
        course_title=course_title,
        course_slug=course_slug,
        drive_folder_url=drive_folder_url,
        drive_output_folder_id=drive_output_folder_id,
        gdrive_token_json=tok_json,
        synth_backend=synth_backend,
        skip_drive_upload=bool(local_out_dir and not drive_output_folder_id),
    )

    colab_bin = shutil.which("colab") or "colab"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(script_src)
        script_path = Path(tmp.name)

    gpu_candidates = ["L4", "A100", "T4"] if gpu == "auto" else [g.strip() for g in gpu.split(",") if g.strip()]
    base_cmd = [colab_bin]
    if auth_mode == "adc":
        base_cmd.append("--auth=adc")
    try:
        last_exc: Exception | None = None
        for candidate_gpu in gpu_candidates:
            session_name = f"cp-{uuid.uuid4().hex[:6]}"
            print(f"[colab_runner] Trying Colab GPU: {candidate_gpu} (session {session_name})", flush=True)
            try:
                subprocess.run(
                    [*base_cmd, "new", "-s", session_name, "--gpu", candidate_gpu],
                    stdin=subprocess.DEVNULL,
                    check=True,
                    text=True,
                    capture_output=capture_output,
                )
                try:
                    res = subprocess.run(
                        [*base_cmd, "exec", "-s", session_name, "--timeout", "0", "-f", str(script_path)],
                        stdin=subprocess.DEVNULL,
                        check=True,
                        text=True,
                        capture_output=capture_output,
                    )
                    if local_out_dir:
                        dest_dir = Path(local_out_dir)
                        dest_dir.mkdir(parents=True, exist_ok=True)
                        tar_dest = dest_dir / "output_bundle.tar.gz"
                        subprocess.run(
                            [*base_cmd, "download", "-s", session_name, "/content/course_work/output_bundle.tar.gz", str(tar_dest)],
                            stdin=subprocess.DEVNULL,
                            check=True,
                            text=True,
                            capture_output=capture_output,
                        )
                        with tarfile.open(tar_dest, "r:gz") as tf:
                            tf.extractall(dest_dir, filter="data")
                        print(f"[colab_runner] Extracted outputs to {dest_dir}", flush=True)
                    return res
                finally:
                    subprocess.run(
                        [*base_cmd, "stop", "-s", session_name],
                        stdin=subprocess.DEVNULL,
                        check=False,
                        text=True,
                        capture_output=capture_output,
                    )
            except subprocess.CalledProcessError as exc:
                last_exc = exc
                if len(gpu_candidates) > 1:
                    print(f"[colab_runner] {candidate_gpu} failed (exit {exc.returncode}); trying next GPU...", flush=True)
                    continue
                raise
        assert last_exc is not None
        raise last_exc
    finally:
        script_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run course-colab-pipeline headlessly on Google Colab GPU.")
    parser.add_argument("--check-auth", action="store_true", help="Verify Colab CLI auth status without starting a VM")
    parser.add_argument("--auth-mode", choices=["oauth2", "adc"], default="oauth2")
    parser.add_argument("--drive-url", help="Source Google Drive folder URL or ID")
    parser.add_argument("--drive-out-id", help="Optional destination Google Drive folder ID for outputs")
    parser.add_argument("--title", default="Course Study Guide")
    parser.add_argument("--slug", default="course-guide")
    parser.add_argument("--gpu", default="auto", help="Colab GPU (auto tries L4->A100->T4, or specify T4/L4/G4/A100/H100)")
    parser.add_argument("--synth-backend", choices=["auto", "gemini", "local_qwen", "none"], default="auto")
    parser.add_argument("--local-out", help="Download output_bundle.tar.gz to this local directory before stopping VM")
    args = parser.parse_args()

    if args.check_auth:
        ok, msg = check_colab_auth(args.auth_mode)
        print(msg)
        return 0 if ok else 1

    if not args.drive_url:
        parser.error("--drive-url is required unless --check-auth is used.")
        return 2

    proc = run_on_colab(
        course_title=args.title,
        course_slug=args.slug,
        drive_folder_url=args.drive_url,
        drive_output_folder_id=args.drive_out_id,
        gpu=args.gpu,
        auth_mode=args.auth_mode,
        capture_output=False,
        synth_backend=args.synth_backend,
        local_out_dir=args.local_out,
    )
    if proc.stdout:
        print(proc.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
