"""Structured VLM output parsing, 0..1000 grounding normalization, and lecture-timeline bundling."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any

VALID_KINDS = {"GUI_DEMO", "WHITEBOARD", "SLIDE_ANNOTATED", "SLIDE", "OTHER"}
VALID_MARK_KINDS = {"box", "circle", "click", "type", "highlight", "arrow"}
VALID_ROLES = {"v", "c", "r", "k", "g", "a"}
EDGE_MIN = 12.0
EDGE_MAX = 988.0


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _num(val: Any) -> float | None:
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _format_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _box_from_item(item: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """Extract (x, y, w, h) in 0..1000 from box_2d [ymin, xmin, ymax, xmax] or {x, y, w, h}."""
    b2d = item.get("box_2d")
    if isinstance(b2d, (list, tuple)) and len(b2d) == 4:
        nums = [_num(v) for v in b2d]
        if all(v is not None for v in nums):
            y1, x1, y2, x2 = nums  # type: ignore[misc]
            xmin, xmax = sorted((x1, x2))
            ymin, ymax = sorted((y1, y2))
            return xmin, ymin, xmax - xmin, ymax - ymin

    x, y, w, h = _num(item.get("x")), _num(item.get("y")), _num(item.get("w")), _num(item.get("h"))
    if x is not None and y is not None and w is not None and h is not None:
        return x, y, w, h
    return None


def _clamp_rect(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float] | None:
    if w < 4 or h < 4 or (w > 950 and h > 950):
        return None
    x1 = _clamp(x, EDGE_MIN, EDGE_MAX - 4)
    y1 = _clamp(y, EDGE_MIN, EDGE_MAX - 4)
    x2 = _clamp(x + w, x1 + 4, EDGE_MAX)
    y2 = _clamp(y + h, y1 + 4, EDGE_MAX)
    cw, ch = x2 - x1, y2 - y1
    if cw < 4 or ch < 4 or (cw > 950 and ch > 950):
        return None
    return round(x1, 1), round(y1, 1), round(cw, 1), round(ch, 1)


def normalize_marks(raw_marks: Any, max_marks: int = 4) -> list[dict[str, Any]]:
    """Normalize Gemini/Qwen 0..1000 marks into safe walkthrough.js overlay objects."""
    if not isinstance(raw_marks, list):
        return []
    out: list[dict[str, Any]] = []
    next_n = 1
    for raw in raw_marks[:max_marks]:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind") or "box").lower().strip()
        if kind not in VALID_MARK_KINDS:
            kind = "box"
        label = str(raw.get("label") or "").strip()[:64]
        role = str(raw.get("role") or "").strip().lower()
        mark: dict[str, Any] = {"kind": kind}
        if label:
            mark["label"] = label
        if role in VALID_ROLES:
            mark["role"] = role

        if kind in ("box", "type", "highlight"):
            rect = _box_from_item(raw)
            if not rect:
                continue
            clamped = _clamp_rect(*rect)
            if not clamped:
                continue
            mark["x"], mark["y"], mark["w"], mark["h"] = clamped
            if kind == "type":
                val = str(raw.get("value") or "").strip()
                if val:
                    mark["value"] = val[:80]
        elif kind == "circle":
            rect = _box_from_item(raw)
            if rect:
                rx, ry, rw, rh = rect
                cx = rx + rw / 2.0
                cy = ry + rh / 2.0
                r = max(rw, rh) / 2.0
            else:
                cx_n, cy_n, r_n = _num(raw.get("x")), _num(raw.get("y")), _num(raw.get("r"))
                if cx_n is None or cy_n is None:
                    continue
                cx, cy, r = cx_n, cy_n, r_n if r_n is not None else 36.0
            r = _clamp(r, 18.0, 85.0)
            cx = _clamp(cx, EDGE_MIN + r, EDGE_MAX - r)
            cy = _clamp(cy, EDGE_MIN + r, EDGE_MAX - r)
            mark["x"], mark["y"], mark["r"] = round(cx, 1), round(cy, 1), round(r, 1)
        elif kind == "click":
            cx_n, cy_n = _num(raw.get("x")), _num(raw.get("y"))
            if cx_n is None or cy_n is None:
                rect = _box_from_item(raw)
                if not rect:
                    continue
                cx_n = rect[0] + rect[2] / 2.0
                cy_n = rect[1] + rect[3] / 2.0
            mark["x"] = round(_clamp(cx_n, EDGE_MIN, EDGE_MAX), 1)
            mark["y"] = round(_clamp(cy_n, EDGE_MIN, EDGE_MAX), 1)
        elif kind == "arrow":
            p_from = raw.get("from")
            p_to = raw.get("to")
            if not (isinstance(p_from, (list, tuple)) and len(p_from) == 2 and isinstance(p_to, (list, tuple)) and len(p_to) == 2):
                continue
            fx, fy, tx, ty = _num(p_from[0]), _num(p_from[1]), _num(p_to[0]), _num(p_to[1])
            if None in (fx, fy, tx, ty):
                continue
            mark["from"] = [round(_clamp(fx, EDGE_MIN, EDGE_MAX), 1), round(_clamp(fy, EDGE_MIN, EDGE_MAX), 1)]  # type: ignore[arg-type]
            mark["to"] = [round(_clamp(tx, EDGE_MIN, EDGE_MAX), 1), round(_clamp(ty, EDGE_MIN, EDGE_MAX), 1)]  # type: ignore[arg-type]

        if kind in ("box", "circle", "click", "type"):
            n_val = raw.get("n")
            if isinstance(n_val, int) and 1 <= n_val <= 9:
                mark["n"] = n_val
                next_n = max(next_n, n_val + 1)
            elif label:
                mark["n"] = next_n
                next_n += 1
        out.append(mark)
    return out


def normalize_hotspot(raw_hotspot: Any) -> dict[str, Any] | None:
    """Normalize an interactive hotspot target into walkthrough.js format."""
    if not isinstance(raw_hotspot, dict):
        return None
    q = str(raw_hotspot.get("q") or "").strip()
    if not q:
        return None
    target = raw_hotspot.get("target")
    rect: tuple[float, float, float, float] | None = None
    if isinstance(target, (list, tuple)) and len(target) == 4:
        nums = [_num(v) for v in target]
        if all(v is not None for v in nums):
            rect = (nums[0], nums[1], nums[2], nums[3])  # type: ignore[assignment]
    if rect is None:
        rect = _box_from_item(raw_hotspot)
    if rect is None:
        return None
    clamped = _clamp_rect(*rect)
    if not clamped:
        return None
    return {
        "q": q[:160],
        "target": list(clamped),
        "ok": str(raw_hotspot.get("ok") or "Spot on.").strip()[:160],
        "hint": str(raw_hotspot.get("hint") or "Look closely at the active control.").strip()[:160],
    }


def normalize_check(raw_check: Any) -> dict[str, str] | None:
    """Normalize a domain micro-check object, rejecting meta-questions about slides/notes."""
    if not isinstance(raw_check, dict):
        return None
    q = str(raw_check.get("q") or "").strip()
    correct = str(raw_check.get("correct") or "").strip()
    wrong = str(raw_check.get("wrong") or "").strip()
    if not (q and correct and wrong):
        return None
    low = f"{q} {correct}".lower()
    if "exam depth captures" in low or "where do exact button clicks" in low:
        return None
    return {
        "q": q[:200],
        "correct": correct[:140],
        "wrong": wrong[:140],
        "why_ok": str(raw_check.get("why_ok") or "Matches the demonstrated concept.").strip()[:200],
        "why_wrong": str(raw_check.get("why_wrong") or "Check the highlighted step above.").strip()[:200],
    }


def build_vlm_keyframe_prompt(nearby_text: str, has_prev: bool = False, compact: bool = False) -> str:
    """Build the shared grounded VLM prompt for Gemini, Colab runner, and notebook."""
    frame_note = (
        "Image 1 is the previous screen state; Image 2 is the new state. "
        "Compare them carefully and place marks on Image 2 only. "
        if has_prev
        else ""
    )
    max_marks = 2 if compact else 4
    extra_keys = (
        ""
        if compact
        else (
            '  "hotspot": {"q": "Click where...", "box_2d": [ymin, xmin, ymax, xmax], "ok": "...", "hint": "..."} or null,\n'
            '  "check": {"q": "<domain question>", "correct": "...", "wrong": "...", "why_ok": "...", "why_wrong": "..."} or null,\n'
        )
    )
    return (
        f"{frame_note}"
        "Return valid JSON only with these keys:\n"
        "{\n"
        '  "kind": "GUI_DEMO" | "WHITEBOARD" | "SLIDE_ANNOTATED" | "SLIDE" | "OTHER",\n'
        '  "app_or_topic": "<concise app/window name or whiteboard topic>",\n'
        '  "action_title": "<3-7 word imperative step title>",\n'
        '  "summary": "<one plain-English sentence, <=26 words>",\n'
        '  "details": "<exact menus/buttons clicked, values entered, or equations/diagrams>",\n'
        '  "key_concept": "<short concept name, <=48 chars>",\n'
        '  "cmd": "<exact terminal command or input value if applicable, else empty string>",\n'
        '  "trap": "<concrete student mistake to avoid, else empty string>",\n'
        f'  "marks": [{{"kind": "box"|"circle"|"click"|"type"|"highlight"|"arrow", "label": "<short label>", '
        '"box_2d": [ymin, xmin, ymax, xmax], "value": "<optional>", "role": "v"|"c"|"r"|"k"|"g"|"a"}}],\n'
        f"{extra_keys}"
        "}\n"
        f"Rules: Put 0-{max_marks} tight 0..1000 marks directly on the active button, cell, text, or equation "
        "(never empty background; keep coordinates inside [12, 988]; for arrow use from:[x,y], to:[x,y]). "
        "Never ask meta-questions about slides, timestamps, or notes.\n"
        f"Spoken context (+/-20s): {nearby_text[:800]}"
    )


def parse_vlm_response(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON (or fallback text) from VLM keyframe analysis."""
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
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
                "action_title": str(data.get("action_title") or "").strip(),
                "summary": str(data.get("summary") or "").strip(),
                "details": str(data.get("details") or data.get("instructions") or data.get("transcription") or "").strip(),
                "key_concept": str(data.get("key_concept") or "").strip(),
                "cmd": str(data.get("cmd") or "").strip(),
                "trap": str(data.get("trap") or "").strip(),
                "marks": normalize_marks(data.get("marks")),
                "hotspot": normalize_hotspot(data.get("hotspot")),
                "check": normalize_check(data.get("check")),
            }
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    fields: dict[str, str] = {}
    for ln in cleaned.splitlines():
        m = re.match(
            r"^\s*(kind|app_or_topic|topic|app_name|action_title|summary|details|key_concept|cmd|trap)\s*:\s*(.+)$",
            ln,
            re.IGNORECASE,
        )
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
        "action_title": fields.get("action_title") or "",
        "summary": fields.get("summary") or first_line[:160],
        "details": fields.get("details") or cleaned,
        "key_concept": fields.get("key_concept") or "",
        "cmd": fields.get("cmd") or "",
        "trap": fields.get("trap") or "",
        "marks": [],
        "hotspot": None,
        "check": None,
    }


def _short_label(raw: str | None, fallback: str) -> str:
    txt = re.sub(r"\s+", " ", (raw or "").strip())
    if not txt or txt.lower() in {"whiteboard", "classroom app", "app", "other"}:
        return fallback[:18]
    if len(txt) <= 18:
        return txt
    cut = txt[:18].rsplit(" ", 1)[0].strip()
    return (cut or txt[:18]).rstrip(" ·:-")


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
        events = [*b["gui_steps"], *b["whiteboards"]]

        topic = (
            (lead_gui.get("action_title") if lead_gui else None)
            or (lead_wb.get("action_title") if lead_wb else None)
            or (lead_wb.get("topic") if lead_wb else None)
            or (lead_gui.get("app_name") if lead_gui else None)
            or f"{stem} ({span_label})"
        )
        bigidea = (
            (lead_gui.get("summary") if lead_gui else None)
            or (lead_wb.get("summary") if lead_wb else None)
            or (lead_wb.get("transcription") if lead_wb else None)
            or (lead_gui.get("instructions") if lead_gui else None)
            or lead_quote
            or f"Walkthrough and lecture notes from {stem} during {span_label}."
        )
        term = (
            (lead_wb.get("key_concept") if lead_wb else None)
            or (lead_gui.get("key_concept") if lead_gui else None)
            or (lead_wb.get("topic") if lead_wb else None)
            or topic
        )
        term_desc = (
            (lead_wb.get("summary") if lead_wb else None)
            or (lead_gui.get("summary") if lead_gui else None)
            or (lead_gui.get("instructions") if lead_gui else None)
            or (lead_wb.get("transcription") if lead_wb else None)
            or lead_quote
            or f"Concepts and visual actions demonstrated during {span_label}."
        )
        example = (
            f"{lead_gui.get('app_name', 'App')}: {lead_gui.get('instructions', '')}"
            if lead_gui
            else (lead_wb.get("transcription", "") if lead_wb else lead_quote)
        )
        traps = [str(ev["trap"]).strip() for ev in events if str(ev.get("trap") or "").strip()]
        best_check = next((ev.get("check") for ev in events if isinstance(ev.get("check"), dict)), None)
        short_cand = (
            (lead_gui.get("key_concept") if lead_gui else None)
            or (lead_wb.get("key_concept") if lead_wb else None)
            or (lead_gui.get("action_title") if lead_gui else None)
            or (lead_wb.get("topic") if lead_wb else None)
        )
        short = _short_label(short_cand, f"Part {len(stations) + 1} · {_format_ts(start_t)}")

        stations.append({
            "short": short,
            "title": str(topic)[:90],
            "bigidea": str(bigidea),
            "term": str(term)[:80],
            "term_desc": str(term_desc),
            "example": str(example or f"Inspect the walkthrough steps for {topic}."),
            "traps": traps,
            "check": best_check,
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
                "traps": [],
                "check": None,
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
