"""Structured VLM output parsing and lecture-timeline module synthesis."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any

VALID_KINDS = {"GUI_DEMO", "WHITEBOARD", "SLIDE_ANNOTATED", "SLIDE", "OTHER"}


def _format_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def parse_vlm_response(raw_text: str) -> dict[str, str]:
    """Parse structured JSON (or fallback text) from Qwen-VL keyframe analysis."""
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    candidate = fenced.group(1) if fenced else cleaned
    if not candidate.startswith("{"):
        brace_match = re.search(r"\{.*\}", candidate, re.DOTALL)
        if brace_match:
            candidate = brace_match.group(0)

    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            kind = str(data.get("kind", "OTHER")).upper().strip()
            if kind not in VALID_KINDS:
                kind = "OTHER"
            return {
                "kind": kind,
                "app_or_topic": str(data.get("app_or_topic") or data.get("topic") or data.get("app_name") or "").strip(),
                "summary": str(data.get("summary") or "").strip(),
                "details": str(data.get("details") or data.get("instructions") or data.get("transcription") or "").strip(),
                "key_concept": str(data.get("key_concept") or "").strip(),
            }
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    fields: dict[str, str] = {}
    for ln in cleaned.splitlines():
        m = re.match(r"^\s*(kind|app_or_topic|topic|app_name|summary|details|key_concept)\s*:\s*(.+)$", ln, re.IGNORECASE)
        if m:
            fields[m.group(1).lower()] = m.group(2).strip().strip('"')

    upper = cleaned.upper()
    raw_kind = fields.get("kind", "").upper()
    if raw_kind in VALID_KINDS:
        kind = raw_kind
    elif "GUI_DEMO" in upper:
        kind = "GUI_DEMO"
    elif "WHITEBOARD" in upper:
        kind = "WHITEBOARD"
    elif "SLIDE_ANNOTATED" in upper:
        kind = "SLIDE_ANNOTATED"
    elif "SLIDE" in upper:
        kind = "SLIDE"
    else:
        kind = "OTHER"

    first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith("```")), "")
    return {
        "kind": kind,
        "app_or_topic": fields.get("app_or_topic") or fields.get("topic") or fields.get("app_name") or ("Classroom App" if kind == "GUI_DEMO" else "Whiteboard"),
        "summary": fields.get("summary") or first_line[:160],
        "details": fields.get("details") or cleaned,
        "key_concept": fields.get("key_concept") or "",
    }


def _chunk_video_events(
    video_name: str,
    transcripts: list[dict[str, Any]],
    gui_steps: list[dict[str, Any]],
    whiteboards: list[dict[str, Any]],
    max_stations: int = 7,
    target_window_sec: float = 1200.0,
) -> list[dict[str, Any]]:
    """Split one lecture video into chronological stations (at most max_stations)."""
    all_ts = (
        [float(s.get("start_sec", 0.0)) for s in transcripts]
        + [float(g.get("timestamp_sec", 0.0)) for g in gui_steps]
        + [float(w.get("timestamp_sec", 0.0)) for w in whiteboards]
    )
    max_ts = max(all_ts, default=0.0)
    num_chunks = max(1, min(max_stations, math.ceil((max_ts + 1.0) / target_window_sec)))
    window_sec = max(target_window_sec, (max_ts + 1.0) / num_chunks)

    buckets: list[dict[str, list[dict[str, Any]]]] = [
        {"verbatim": [], "gui_steps": [], "whiteboards": []} for _ in range(num_chunks)
    ]
    for seg in transcripts:
        idx = min(num_chunks - 1, int(float(seg.get("start_sec", 0.0)) // window_sec))
        buckets[idx]["verbatim"].append(seg)
    for gui in gui_steps:
        idx = min(num_chunks - 1, int(float(gui.get("timestamp_sec", 0.0)) // window_sec))
        buckets[idx]["gui_steps"].append(gui)
    for wb in whiteboards:
        idx = min(num_chunks - 1, int(float(wb.get("timestamp_sec", 0.0)) // window_sec))
        buckets[idx]["whiteboards"].append(wb)

    stations: list[dict[str, Any]] = []
    stem = re.sub(r"\.[^.]+$", "", video_name)
    for idx, b in enumerate(buckets):
        if not (b["verbatim"] or b["gui_steps"] or b["whiteboards"]):
            continue
        start_t = idx * window_sec
        end_t = (idx + 1) * window_sec
        span_label = f"{_format_ts(start_t)}-{_format_ts(min(end_t, max_ts or end_t))}"

        lead_wb = b["whiteboards"][0] if b["whiteboards"] else None
        lead_gui = b["gui_steps"][0] if b["gui_steps"] else None
        lead_quote = b["verbatim"][0]["text"] if b["verbatim"] else ""

        topic = (
            (lead_wb.get("topic") if lead_wb else None)
            or (lead_gui.get("app_name") if lead_gui else None)
            or f"{stem} ({span_label})"
        )
        bigidea = (
            (lead_wb.get("transcription") if lead_wb else None)
            or (lead_gui.get("instructions") if lead_gui else None)
            or lead_quote
            or f"Walkthrough and lecture notes from {stem} during {span_label}."
        )
        term = (lead_wb.get("key_concept") if lead_wb else None) or (lead_gui.get("key_concept") if lead_gui else None) or topic
        term_desc = (
            (lead_wb.get("summary") if lead_wb else None)
            or (lead_gui.get("summary") if lead_gui else None)
            or lead_quote
            or f"Concepts and visual actions demonstrated during {span_label}."
        )
        example = (
            f"{lead_gui.get('app_name', 'App')}: {lead_gui.get('instructions', '')}"
            if lead_gui
            else (lead_wb.get("transcription", "") if lead_wb else lead_quote)
        )

        stations.append({
            "short": f"Part {len(stations) + 1} · {_format_ts(start_t)}",
            "title": str(topic)[:90],
            "bigidea": str(bigidea),
            "term": str(term)[:80],
            "term_desc": str(term_desc),
            "example": str(example or "Inspect the captured frames and transcript below."),
            "slides": [],
            "gui_steps": b["gui_steps"],
            "whiteboards": b["whiteboards"],
            "verbatim": b["verbatim"],
        })
    return stations


def build_course_bundle(
    course_title: str,
    course_slug: str,
    slides: list[dict[str, Any]],
    transcript_segments: list[dict[str, Any]],
    gui_steps: list[dict[str, Any]],
    whiteboards: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble extracted artifacts into a Metro-ready multi-module bundle."""
    modules: list[dict[str, Any]] = []

    slides_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sl in slides:
        slides_by_file[str(sl.get("source_file", "Slides"))].append(sl)

    if slides_by_file:
        slide_stations: list[dict[str, Any]] = []
        for deck_name, deck_slides in slides_by_file.items():
            lead = deck_slides[0]
            notes_sample = next((s["speaker_notes"] for s in deck_slides if s.get("speaker_notes")), "")
            body_sample = " ".join(lead.get("body_lines", [])[:2])
            slide_stations.append({
                "short": re.sub(r"\.[^.]+$", "", deck_name)[:18].strip(),
                "title": lead.get("title") or deck_name,
                "bigidea": body_sample or f"Slide deck {deck_name} ({len(deck_slides)} slides).",
                "term": lead.get("title") or deck_name,
                "term_desc": notes_sample or body_sample or f"{len(deck_slides)} extracted slides from {deck_name}.",
                "example": f"Deck contains {len(deck_slides)} slides with text and speaker notes.",
                "slides": deck_slides,
                "gui_steps": [],
                "whiteboards": [],
                "verbatim": [],
            })
        modules.append({"name": "Slide Decks", "stations": slide_stations[:7]})

    seen_videos: dict[str, None] = {}
    for item in (*transcript_segments, *gui_steps, *whiteboards):
        v = str(item.get("source_video", ""))
        if v:
            seen_videos.setdefault(v, None)
    videos = list(seen_videos.keys())

    remaining_slots = max(1, 6 - len(modules))
    if len(videos) <= remaining_slots:
        for v_name in videos:
            v_segs = [s for s in transcript_segments if s.get("source_video") == v_name]
            v_gui = [g for g in gui_steps if g.get("source_video") == v_name]
            v_wb = [w for w in whiteboards if w.get("source_video") == v_name]
            stations = _chunk_video_events(v_name, v_segs, v_gui, v_wb, max_stations=7)
            if stations:
                label = re.sub(r"\.[^.]+$", "", v_name)
                modules.append({"name": label[:32], "stations": stations})
    else:
        batch_size = math.ceil(len(videos) / remaining_slots)
        for b_idx in range(0, len(videos), batch_size):
            batch = videos[b_idx : b_idx + batch_size]
            per_video_cap = max(1, 7 // len(batch))
            batch_stations: list[dict[str, Any]] = []
            for v_name in batch:
                v_segs = [s for s in transcript_segments if s.get("source_video") == v_name]
                v_gui = [g for g in gui_steps if g.get("source_video") == v_name]
                v_wb = [w for w in whiteboards if w.get("source_video") == v_name]
                batch_stations.extend(_chunk_video_events(v_name, v_segs, v_gui, v_wb, max_stations=per_video_cap))
            if batch_stations:
                first_stem = re.sub(r"\.[^.]+$", "", batch[0])[:14]
                last_stem = re.sub(r"\.[^.]+$", "", batch[-1])[:14]
                mod_name = first_stem if len(batch) == 1 else f"{first_stem}..{last_stem}"
                modules.append({"name": mod_name[:32], "stations": batch_stations[:7]})

    return {
        "course_title": course_title,
        "course_slug": course_slug,
        "modules": modules,
        "slides": slides,
        "transcript_segments": transcript_segments,
        "gui_steps": gui_steps,
        "whiteboards": whiteboards,
    }
