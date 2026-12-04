"""Single-command CLI entrypoint for Gemini App Tasks (Mobile/Web) & local runs."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from course_pipeline.bundle_builder import build_course_bundle, parse_vlm_response
from course_pipeline.metro_export import export_to_metro_guide
from course_pipeline.pptx_extract import extract_pptx_text, render_pptx_to_pngs
from course_pipeline.qa_index import build_course_index
from course_pipeline.video_frames import Keyframe, extract_unique_keyframes

COLAB_NOTEBOOK_URL = (
    "https://colab.research.google.com/github/timsurrealedu/course-colab-pipeline/blob/main/colab/process_course_folder.ipynb"
)


def _select_keyframes(kfs: list[Keyframe], limit: int) -> list[Keyframe]:
    if len(kfs) <= limit:
        return kfs
    top_idx = {i for i, _ in sorted(enumerate(kfs), key=lambda x: x[1].change_score, reverse=True)[:limit]}
    return [kfs[i] for i in sorted(top_idx)]


def cmd_extract(args: argparse.Namespace) -> dict[str, Any]:
    in_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    cache = out_dir / "_cache"
    slides_dir = cache / "slide_pngs"
    kf_dir = cache / "keyframes"
    for d in (out_dir, cache, slides_dir, kf_dir):
        d.mkdir(parents=True, exist_ok=True)

    existing_bundle = next(
        (str(p) for p in (in_dir / "_metro_export" / "course_bundle.json", in_dir / "course_bundle.json") if p.is_file()),
        None,
    )

    slides_data: list[dict[str, Any]] = []
    for pptx in sorted(in_dir.rglob("*.pptx")):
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

    mp4_files = sorted(in_dir.rglob("*.mp4"))
    total_video_mb = round(sum(p.stat().st_size for p in mp4_files) / (1024 * 1024), 2)
    keyframes: list[dict[str, Any]] = []

    if mp4_files and (total_video_mb <= 150.0 or args.force_extract):
        for mp4 in mp4_files:
            tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{mp4.parent.name}_{mp4.stem}").strip("_")
            extracted = extract_unique_keyframes(
                mp4,
                kf_dir / tag,
                sample_fps=args.sample_fps,
                min_gap_sec=4.0,
            )
            for kf in _select_keyframes(extracted, args.max_kf_per_video):
                keyframes.append(asdict(kf))

    if existing_bundle:
        mode = "existing_bundle"
    elif mp4_files and total_video_mb > 150.0 and not args.force_extract:
        mode = "colab"
    else:
        mode = "native_vision"

    manifest: dict[str, Any] = {
        "recommended_mode": mode,
        "colab_url": COLAB_NOTEBOOK_URL,
        "total_video_mb": total_video_mb,
        "slides": slides_data,
        "keyframes": keyframes,
        "existing_bundle": existing_bundle,
    }
    manifest_path = out_dir / "task_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "recommended_mode": mode,
        "manifest_path": str(manifest_path),
        "slides_count": len(slides_data),
        "videos_count": len(mp4_files),
        "total_video_mb": total_video_mb,
        "keyframes_count": len(keyframes),
        "existing_bundle": existing_bundle,
        "colab_url": COLAB_NOTEBOOK_URL,
    }


def _load_annotations(ann_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    raw_text = ann_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return records
    if raw_text.startswith("["):
        items = json.loads(raw_text)
        return [x for x in items if isinstance(x, dict)]
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            records.append(obj)
    return records


def cmd_build(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_bundle:
        bundle = json.loads(Path(args.from_bundle).read_text(encoding="utf-8"))
        if args.title:
            bundle["course_title"] = args.title
        if args.slug:
            bundle["course_slug"] = args.slug
    else:
        manifest_path = Path(args.manifest) if args.manifest else (out_dir / "task_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        slides = manifest.get("slides", [])
        transcript_segments = manifest.get("transcript_segments", [])
        kf_by_path = {k.get("image_path"): k for k in manifest.get("keyframes", []) if isinstance(k, dict)}

        gui_steps: list[dict[str, Any]] = []
        whiteboards: list[dict[str, Any]] = []
        if args.from_annotations:
            for rec in _load_annotations(Path(args.from_annotations)):
                parsed = parse_vlm_response(json.dumps(rec)) if "marks" not in rec or "box_2d" in json.dumps(rec) else rec
                img_path = str(rec.get("image_path") or "")
                meta = kf_by_path.get(img_path, {})
                src_vid = str(rec.get("source_video") or meta.get("source_video") or "lesson.mp4")
                ts_sec = float(rec.get("timestamp_sec") if rec.get("timestamp_sec") is not None else meta.get("timestamp_sec", 0.0))
                kind = str(parsed.get("kind") or rec.get("kind") or "OTHER").upper()
                if kind == "GUI_DEMO":
                    gui_steps.append({
                        "source_video": src_vid,
                        "timestamp_sec": ts_sec,
                        "app_name": parsed.get("app_or_topic") or rec.get("app_name") or "Classroom App",
                        "action_title": parsed.get("action_title") or "",
                        "instructions": parsed.get("details") or parsed.get("summary") or "",
                        "summary": parsed.get("summary") or "",
                        "key_concept": parsed.get("key_concept") or "",
                        "cmd": parsed.get("cmd") or "",
                        "trap": parsed.get("trap") or "",
                        "marks": parsed.get("marks") or [],
                        "hotspot": parsed.get("hotspot"),
                        "check": parsed.get("check"),
                        "image_path": img_path,
                    })
                elif kind in ("WHITEBOARD", "SLIDE_ANNOTATED"):
                    whiteboards.append({
                        "source_video": src_vid,
                        "timestamp_sec": ts_sec,
                        "topic": parsed.get("app_or_topic") or rec.get("topic") or "Whiteboard",
                        "action_title": parsed.get("action_title") or "",
                        "transcription": parsed.get("details") or parsed.get("summary") or "",
                        "summary": parsed.get("summary") or "",
                        "key_concept": parsed.get("key_concept") or "",
                        "trap": parsed.get("trap") or "",
                        "marks": parsed.get("marks") or [],
                        "hotspot": parsed.get("hotspot"),
                        "check": parsed.get("check"),
                        "image_path": img_path,
                    })

        bundle = build_course_bundle(
            course_title=args.title,
            course_slug=args.slug,
            slides=slides,
            transcript_segments=transcript_segments,
            gui_steps=gui_steps,
            whiteboards=whiteboards,
        )

    bundle_path = out_dir / "course_bundle.json"
    db_path = out_dir / "course_kb.sqlite"
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    build_course_index(bundle, db_path)
    guide_dir = export_to_metro_guide(bundle, out_dir / args.slug)

    result: dict[str, Any] = {
        "bundle_path": str(bundle_path),
        "db_path": str(db_path),
        "guide_dir": str(guide_dir),
    }

    if args.metro_dir:
        metro_tools = Path(args.metro_dir) / "tools"
        subprocess.run([sys.executable, str(metro_tools / "check.py"), str(guide_dir)], check=True)
        audit_dir = out_dir / "_cache" / "audit_marks"
        subprocess.run([sys.executable, str(metro_tools / "audit_marks.py"), str(guide_dir), "--out", str(audit_dir)], check=True)
        build_cmd = [sys.executable, str(metro_tools / "build.py"), str(guide_dir)]
        html_out = Path(args.html_out) if args.html_out else (guide_dir / "out" / f"{args.slug}.html")
        build_cmd.extend(["--out", str(html_out)])
        subprocess.run(build_cmd, check=True)
        result["html_path"] = str(html_out)
        result["audit_dir"] = str(audit_dir)

    return result


def cmd_colab_link(args: argparse.Namespace) -> dict[str, Any]:
    drive_base = args.drive_base.strip().rstrip("/")
    if not drive_base.startswith("/content/drive"):
        drive_base = f"/content/drive/{drive_base.lstrip('/')}"
    course = args.course
    if not course and args.course_dir:
        parts = [p for p in Path(args.course_dir).parts if p not in ("/", "content", "drive")]
        course = parts[-1] if parts else "course"
        if len(parts) > 1:
            drive_base = "/content/drive/" + "/".join(parts[:-1])
    course = course or "comphys"

    form_values = {
        "DRIVE_BASE": drive_base,
        "COURSE": course,
        "STREAM_KIND": args.stream,
        "SOURCE_LINK": args.source_link or "",
        "COURSE_TITLE": args.title,
        "COURSE_SLUG": args.slug,
        "SCAN_STREAM_ONLY": bool(args.scan_stream_only),
    }
    snippet = "\n".join(f"{k} = {v!r}" for k, v in form_values.items())
    return {
        "colab_url": COLAB_NOTEBOOK_URL,
        "form_values": form_values,
        "config_snippet": snippet,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gemini App Tasks & local entrypoint for course-colab-pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract PPTX text and video keyframes into task_manifest.json")
    p_ext.add_argument("--input-dir", required=True)
    p_ext.add_argument("--out-dir", required=True)
    p_ext.add_argument("--max-kf-per-video", type=int, default=25)
    p_ext.add_argument("--sample-fps", type=float, default=0.5)
    p_ext.add_argument("--force-extract", action="store_true")

    p_bld = sub.add_parser("build", help="Build Metro guide and optional offline HTML from bundle or annotations")
    p_bld.add_argument("--out-dir", required=True)
    p_bld.add_argument("--title", required=True)
    p_bld.add_argument("--slug", required=True)
    p_bld.add_argument("--from-bundle", help="Path to existing course_bundle.json")
    p_bld.add_argument("--from-annotations", help="Path to JSONL/JSON native-vision annotations")
    p_bld.add_argument("--manifest", help="Path to task_manifest.json")
    p_bld.add_argument("--metro-dir", help="Path to metro-study-guide repo for check/audit/build")
    p_bld.add_argument("--html-out", help="Output path for compiled standalone HTML")

    p_col = sub.add_parser("colab-link", help="Print 1-tap Colab URL and Cell 2 Drive form values")
    p_col.add_argument("--course", help="Course slug/name (e.g. comphys, ai, comptech, netpentest, ada)")
    p_col.add_argument("--stream", choices=["classvids", "labvids", "root"], default="classvids")
    p_col.add_argument("--source-link", default="", help="Optional Google Drive folder URL to pull into <course>/<stream>")
    p_col.add_argument("--drive-base", default="MyDrive/UNI/BINUS/SEM3/UAS")
    p_col.add_argument("--scan-stream-only", action="store_true")
    p_col.add_argument("--course-dir", help="Legacy Drive path relative to /content/drive")
    p_col.add_argument("--title", required=True)
    p_col.add_argument("--slug", required=True)

    args = parser.parse_args(argv)
    if args.command == "extract":
        res = cmd_extract(args)
    elif args.command == "build":
        res = cmd_build(args)
    else:
        res = cmd_colab_link(args)

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
