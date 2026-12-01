"""Local CPU + Gemini API multimodal pipeline for audio transcription and before/after keyframe vision."""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

from course_pipeline.bundle_builder import build_course_bundle, parse_vlm_response
from course_pipeline.metro_export import export_to_metro_guide
from course_pipeline.pptx_extract import extract_pptx_text, render_pptx_to_pngs
from course_pipeline.qa_index import build_course_index
from course_pipeline.video_frames import Keyframe, extract_unique_keyframes

GEMINI_BASE = "https://generativelanguage.googleapis.com"


def _api_key(explicit: str | None = None) -> str:
    key = explicit or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    return key


def _post_json(url: str, payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 500, 503) and attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini HTTP {exc.code}: {body[:500]}") from exc
    raise RuntimeError("Gemini request failed after retries")


def _upload_file_gemini(file_path: Path, key: str) -> tuple[str, str]:
    """Upload media file via Gemini resumable upload API and wait until ACTIVE."""
    mime = mimetypes.guess_type(str(file_path))[0] or "audio/mpeg"
    raw = file_path.read_bytes()
    start_req = urllib.request.Request(
        f"{GEMINI_BASE}/upload/v1beta/files?key={key}",
        data=json.dumps({"file": {"display_name": file_path.name}}).encode("utf-8"),
        headers={
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(raw)),
            "X-Goog-Upload-Header-Content-Type": mime,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(start_req, timeout=60) as resp:
        upload_url = resp.headers["X-Goog-Upload-URL"]

    up_req = urllib.request.Request(
        upload_url,
        data=raw,
        headers={
            "Content-Length": str(len(raw)),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        method="POST",
    )
    with urllib.request.urlopen(up_req, timeout=300) as resp:
        meta = json.loads(resp.read().decode("utf-8"))["file"]

    file_name = meta["name"]
    file_uri = meta["uri"]
    for _ in range(30):
        if meta.get("state") == "ACTIVE":
            return file_uri, mime
        time.sleep(2)
        with urllib.request.urlopen(f"{GEMINI_BASE}/v1beta/{file_name}?key={key}", timeout=30) as check_resp:
            meta = json.loads(check_resp.read().decode("utf-8"))
    return file_uri, mime


def _extract_audio_mp3(video_path: Path, out_mp3: Path) -> Path:
    if out_mp3.is_file() and out_mp3.stat().st_size > 0:
        return out_mp3
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(out_mp3)],
        check=True,
        capture_output=True,
    )
    return out_mp3


def _transcribe_audio_gemini(mp3_path: Path, video_name: str, key: str, model: str = "gemini-2.5-flash") -> list[dict[str, Any]]:
    file_uri, mime = _upload_file_gemini(mp3_path, key)
    prompt = (
        "Transcribe the spoken lecture audio verbatim with timestamps. "
        "Return a JSON array of objects, each with keys: start_sec (number), end_sec (number), text (string). "
        "Group into natural 15-30 second utterances. Output JSON only."
    )
    resp = _post_json(
        f"{GEMINI_BASE}/v1beta/models/{model}:generateContent?key={key}",
        {
            "contents": [{"parts": [{"file_data": {"mime_type": mime, "file_uri": file_uri}}, {"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1, "maxOutputTokens": 16384},
        },
        timeout=240,
    )
    raw = resp["candidates"][0]["content"]["parts"][0]["text"].strip()
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        items = json.loads(match.group(0)) if match else []

    out: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict) and str(item.get("text", "")).strip():
            out.append({
                "source_video": video_name,
                "start_sec": round(float(item.get("start_sec", 0.0)), 2),
                "end_sec": round(float(item.get("end_sec", 0.0)), 2),
                "text": str(item["text"]).strip(),
            })
    return out


def _analyze_keyframe_gemini(
    kf: Keyframe,
    nearby_text: str,
    key: str,
    model: str = "gemini-2.5-flash",
) -> dict[str, str]:
    has_prev = bool(kf.prev_image_path and Path(kf.prev_image_path).is_file())
    frame_note = (
        "Image 1 is the previous screen state; Image 2 is the new state. "
        "Compare them carefully to describe what changed, clicked, typed, or drawn. "
        if has_prev
        else ""
    )
    prompt = (
        f"{frame_note}"
        "Return valid JSON only with keys: kind, app_or_topic, summary, details, key_concept. "
        "kind must be one of: GUI_DEMO, WHITEBOARD, SLIDE_ANNOTATED, SLIDE, OTHER. "
        "- GUI_DEMO: software/IDE/terminal/circuit-simulator/web demo; list exact app name, menus/buttons clicked, parameters entered, and visible output in details. "
        "- WHITEBOARD: board/tablet handwriting or drawing; transcribe all equations (LaTeX/ASCII), labels, and diagram structure in details. "
        "- SLIDE_ANNOTATED: slide with live pen/cursor markings or highlights; transcribe the added markings and point emphasized. "
        f"Spoken context (+/-20s): {nearby_text[:800]}"
    )

    parts: list[dict[str, Any]] = []
    if has_prev and kf.prev_image_path:
        b64_prev = base64.b64encode(Path(kf.prev_image_path).read_bytes()).decode("ascii")
        parts.append({"inline_data": {"mime_type": "image/png", "data": b64_prev}})
    b64_curr = base64.b64encode(Path(kf.image_path).read_bytes()).decode("ascii")
    parts.append({"inline_data": {"mime_type": "image/png", "data": b64_curr}})
    parts.append({"text": prompt})

    resp = _post_json(
        f"{GEMINI_BASE}/v1beta/models/{model}:generateContent?key={key}",
        {
            "contents": [{"parts": parts}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1, "maxOutputTokens": 16384},
        },
        timeout=120,
    )
    raw = resp["candidates"][0]["content"]["parts"][0]["text"].strip()
    return parse_vlm_response(raw)


def _select_keyframes_budget(keyframes: list[Keyframe], max_per_video: int) -> list[Keyframe]:
    """Keep all keyframes up to max_per_video, preserving highest-change events evenly."""
    if len(keyframes) <= max_per_video:
        return keyframes
    by_video: dict[str, list[Keyframe]] = {}
    for kf in keyframes:
        by_video.setdefault(kf.source_video, []).append(kf)
    selected: list[Keyframe] = []
    for kfs in by_video.values():
        if len(kfs) <= max_per_video:
            selected.extend(kfs)
            continue
        # Always include the top-change keyframes while preserving chronological order
        top_indices = {
            idx for idx, _ in sorted(enumerate(kfs), key=lambda x: x[1].change_score, reverse=True)[:max_per_video]
        }
        selected.extend(kfs[idx] for idx in sorted(top_indices))
    return selected


def run_course_gemini(
    course_dir: str | Path,
    out_dir: str | Path,
    *,
    course_title: str,
    course_slug: str,
    sample_fps: float = 0.5,
    diff_threshold: float = 0.045,
    patch_threshold: float = 0.08,
    min_gap_sec: float = 4.0,
    max_keyframes_per_video: int = 25,
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Process all PPTX and MP4 files recursively using local keyframes + Gemini multimodal API."""
    key = _api_key(api_key)
    src_dir = Path(course_dir)
    out = Path(out_dir)
    cache = out / "_cache"
    slides_dir = cache / "slide_pngs"
    kf_dir = cache / "keyframes"
    audio_dir = cache / "audio"
    for d in (out, cache, slides_dir, kf_dir, audio_dir):
        d.mkdir(parents=True, exist_ok=True)

    slides_cache = cache / "slides.json"
    if slides_cache.is_file():
        slides_data = json.loads(slides_cache.read_text(encoding="utf-8"))
    else:
        slides_data = []
        for pptx in sorted(src_dir.rglob("*.pptx")):
            pngs = render_pptx_to_pngs(pptx, slides_dir / pptx.stem)
            for idx, sl in enumerate(extract_pptx_text(pptx)):
                slides_data.append({
                    "source_file": sl.source_file,
                    "slide_number": sl.slide_number,
                    "title": sl.title,
                    "body_lines": sl.body_lines,
                    "speaker_notes": sl.speaker_notes,
                    "image_path": str(pngs[idx]) if idx < len(pngs) else None,
                })
        slides_cache.write_text(json.dumps(slides_data, ensure_ascii=False, indent=2), encoding="utf-8")

    transcript_segments: list[dict[str, Any]] = []
    all_keyframes: list[Keyframe] = []
    for mp4 in sorted(src_dir.rglob("*.mp4")):
        tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{mp4.parent.name}_{mp4.stem}").strip("_")
        t_cache = cache / f"{tag}_transcript.json"
        if t_cache.is_file():
            segs = json.loads(t_cache.read_text(encoding="utf-8"))
        else:
            mp3_path = _extract_audio_mp3(mp4, audio_dir / f"{tag}.mp3")
            segs = _transcribe_audio_gemini(mp3_path, mp4.name, key, model=model)
            t_cache.write_text(json.dumps(segs, ensure_ascii=False, indent=2), encoding="utf-8")
        transcript_segments.extend(segs)

        kf_cache = cache / f"{tag}_keyframes.json"
        if kf_cache.is_file():
            kfs = [Keyframe(**item) for item in json.loads(kf_cache.read_text(encoding="utf-8"))]
        else:
            kfs = extract_unique_keyframes(
                mp4,
                kf_dir / tag,
                sample_fps=sample_fps,
                diff_threshold=diff_threshold,
                patch_threshold=patch_threshold,
                min_gap_sec=min_gap_sec,
            )
            kf_cache.write_text(json.dumps([asdict(k) for k in kfs], ensure_ascii=False, indent=2), encoding="utf-8")
        all_keyframes.extend(kfs)

    selected_kfs = _select_keyframes_budget(all_keyframes, max_keyframes_per_video)
    vlm_cache = cache / "vlm_results.jsonl"
    done_by_path: dict[str, dict[str, Any]] = {}
    if vlm_cache.is_file():
        for line in vlm_cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_path[rec["image_path"]] = rec

    pending = [kf for kf in selected_kfs if kf.image_path not in done_by_path]
    if pending:
        print(f"Analyzing {len(pending)} keyframes via {model}...", flush=True)
        with vlm_cache.open("a", encoding="utf-8") as fh:
            for idx, kf in enumerate(pending, start=1):
                nearby_text = " ".join(
                    s["text"]
                    for s in transcript_segments
                    if s["source_video"] == kf.source_video and abs(s["start_sec"] - kf.timestamp_sec) <= 20
                )
                parsed = _analyze_keyframe_gemini(kf, nearby_text, key, model=model)
                rec = {
                    "source_video": kf.source_video,
                    "timestamp_sec": kf.timestamp_sec,
                    "image_path": kf.image_path,
                    **parsed,
                }
                done_by_path[kf.image_path] = rec
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if idx % 10 == 0 or idx == len(pending):
                    print(f"  VLM progress: {idx}/{len(pending)}", flush=True)

    gui_steps, whiteboards = [], []
    for kf in selected_kfs:
        rec = done_by_path.get(kf.image_path)
        if not rec:
            continue
        kind = rec.get("kind", "OTHER")
        if kind == "GUI_DEMO":
            gui_steps.append({
                "source_video": rec["source_video"],
                "timestamp_sec": rec["timestamp_sec"],
                "app_name": rec.get("app_or_topic") or "Classroom App",
                "instructions": rec.get("details") or rec.get("summary") or "",
                "summary": rec.get("summary") or "",
                "key_concept": rec.get("key_concept") or "",
                "image_path": rec["image_path"],
            })
        elif kind in ("WHITEBOARD", "SLIDE_ANNOTATED"):
            whiteboards.append({
                "source_video": rec["source_video"],
                "timestamp_sec": rec["timestamp_sec"],
                "topic": rec.get("app_or_topic") or ("Annotated Slide" if kind == "SLIDE_ANNOTATED" else "Whiteboard"),
                "transcription": rec.get("details") or rec.get("summary") or "",
                "summary": rec.get("summary") or "",
                "key_concept": rec.get("key_concept") or "",
                "image_path": rec["image_path"],
            })

    bundle = build_course_bundle(
        course_title=course_title,
        course_slug=course_slug,
        slides=slides_data,
        transcript_segments=transcript_segments,
        gui_steps=gui_steps,
        whiteboards=whiteboards,
    )
    bundle_path = out / "course_bundle.json"
    db_path = out / "course_kb.sqlite"
    metro_dir = out / course_slug
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    build_course_index(bundle, db_path)
    export_to_metro_guide(bundle, metro_dir)
    return {
        "bundle_path": str(bundle_path),
        "db_path": str(db_path),
        "metro_dir": str(metro_dir),
        "videos": len({k.source_video for k in all_keyframes}),
        "total_keyframes": len(all_keyframes),
        "analyzed_keyframes": len(selected_kfs),
        "transcript_segments": len(transcript_segments),
        "gui_steps": len(gui_steps),
        "whiteboards": len(whiteboards),
        "modules": [m["name"] for m in bundle["modules"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local keyframes + Gemini multimodal course pipeline.")
    parser.add_argument("--course-dir", required=True, help="Directory containing .mp4 and/or .pptx files")
    parser.add_argument("--out-dir", required=True, help="Output directory for bundle, sqlite, and metro export")
    parser.add_argument("--title", required=True, help="Course title")
    parser.add_argument("--slug", required=True, help="Course slug (e.g. comphys-lab)")
    parser.add_argument("--max-kf-per-video", type=int, default=25, help="Max keyframes sent to VLM per video")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model ID")
    args = parser.parse_args()

    result = run_course_gemini(
        args.course_dir,
        args.out_dir,
        course_title=args.title,
        course_slug=args.slug,
        max_keyframes_per_video=args.max_kf_per_video,
        model=args.model,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
