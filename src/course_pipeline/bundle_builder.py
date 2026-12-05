"""Structured VLM output parsing, 0..1000 grounding normalization, and lecture-timeline bundling."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any

VALID_KINDS = {
    "GUI_DEMO",
    "GUI_ACTION",
    "GUI_INSPECTION",
    "TERMINAL",
    "WHITEBOARD",
    "SLIDE_ANNOTATED",
    "SLIDE",
    "OTHER",
}
GUI_KINDS = {"GUI_DEMO", "GUI_ACTION", "GUI_INSPECTION", "TERMINAL"}
BOARD_KINDS = {"WHITEBOARD", "SLIDE_ANNOTATED"}
TERMINAL_APP_TOKENS = ("prompt", "terminal", "powershell", "bash", "shell", "cmd.exe")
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


def _box_from_item(item: dict[str, Any], box_order: str = "yxyx") -> tuple[float, float, float, float] | None:
    """Extract (x, y, w, h) in 0..1000 from box_2d ([ymin,xmin,ymax,xmax] or [xmin,ymin,xmax,ymax]) or {x,y,w,h}."""
    b2d = item.get("box_2d")
    if isinstance(b2d, (list, tuple)) and len(b2d) == 4:
        nums = [_num(v) for v in b2d]
        if all(v is not None for v in nums):
            if box_order == "xyxy":
                x1, y1, x2, y2 = nums  # type: ignore[misc]
            else:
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


def normalize_marks(
    raw_marks: Any,
    max_marks: int = 4,
    *,
    box_order: str = "yxyx",
    frame_kind: str = "",
    app_name: str = "",
) -> list[dict[str, Any]]:
    """Normalize Gemini/Qwen 0..1000 marks into safe walkthrough.js overlay objects."""
    if not isinstance(raw_marks, list):
        return []
    out: list[dict[str, Any]] = []
    next_n = 1
    fk = frame_kind.upper().strip()
    is_terminal_app = fk == "TERMINAL" or any(tok in app_name.lower() for tok in TERMINAL_APP_TOKENS)
    for raw in raw_marks[:max_marks]:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind") or "box").lower().strip()
        if kind not in VALID_MARK_KINDS:
            kind = "box"
        if is_terminal_app and kind == "click":
            continue
        label = str(raw.get("label") or "").strip()[:64]
        role = str(raw.get("role") or "").strip().lower()
        mark: dict[str, Any] = {"kind": kind}
        if label:
            mark["label"] = label
        if role in VALID_ROLES:
            mark["role"] = role

        if kind in ("box", "type", "highlight"):
            rect = _box_from_item(raw, box_order=box_order)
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
            rect = _box_from_item(raw, box_order=box_order)
            if rect:
                rx, ry, rw, rh = rect
                cx = rx + rw / 2.0
                cy = ry + rh / 2.0
                r = max(rw, rh) / 2.0
            else:
                cx_n, cy_n, r_n = _num(raw.get("x")), _num(raw.get("y")), _num(raw.get("r"))
                if cx_n is None or cy_n is None:
                    continue
                cx, cy, r = cx_n, cy_n, r_n if r_n is not None else 28.0
            r = _clamp(r, 16.0, 36.0)
            cx = _clamp(cx, EDGE_MIN + r, EDGE_MAX - r)
            cy = _clamp(cy, EDGE_MIN + r, EDGE_MAX - r)
            mark["x"], mark["y"], mark["r"] = round(cx, 1), round(cy, 1), round(r, 1)
        elif kind == "click":
            cx_n, cy_n = _num(raw.get("x")), _num(raw.get("y"))
            if cx_n is None or cy_n is None:
                rect = _box_from_item(raw, box_order=box_order)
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


def normalize_hotspot(raw_hotspot: Any, *, box_order: str = "yxyx") -> dict[str, Any] | None:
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
        rect = _box_from_item(raw_hotspot, box_order=box_order)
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


def build_transcript_window(
    transcript_segments: list[dict[str, Any]],
    source_video: str,
    timestamp_sec: float,
    before_sec: float = 45.0,
    after_sec: float = 45.0,
    before_chars: int = 600,
    after_chars: int = 800,
) -> str:
    """Return symmetric [Before] and [At/After] spoken context using interval overlap."""
    matches: list[tuple[float, float, str]] = []
    lo, hi = timestamp_sec - before_sec, timestamp_sec + after_sec
    for seg in transcript_segments:
        if seg.get("source_video") != source_video:
            continue
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        s_sec = _num(seg.get("start_sec"))
        if s_sec is None:
            continue
        e_sec = _num(seg.get("end_sec"))
        if e_sec is None:
            e_sec = s_sec
        if e_sec >= lo and s_sec <= hi:
            matches.append((s_sec, e_sec, txt))
    if not matches:
        return ""
    matches.sort(key=lambda x: (x[0], x[1]))
    before_txt = " ".join(txt for _, e_sec, txt in matches if e_sec < timestamp_sec).strip()
    after_txt = " ".join(txt for _, e_sec, txt in matches if e_sec >= timestamp_sec).strip()
    parts: list[str] = []
    if before_txt:
        parts.append(f"[Before]: {before_txt[-before_chars:]}")
    if after_txt:
        parts.append(f"[At/After]: {after_txt[:after_chars]}")
    return "\n".join(parts)


def find_chapter_context(
    course_context: dict[str, Any] | None,
    source_video: str,
    timestamp_sec: float,
) -> dict[str, Any] | None:
    """Find the Pass 0 chapter covering timestamp_sec, enriched with file/env rules."""
    if not isinstance(course_context, dict):
        return None
    videos = course_context.get("videos")
    if not isinstance(videos, dict):
        return None
    v_meta = videos.get(source_video)
    if not isinstance(v_meta, dict):
        return None
    chapters = [c for c in (v_meta.get("chapters") or []) if isinstance(c, dict)]
    if not chapters:
        return None

    chosen = next(
        (
            c
            for c in chapters
            if (_num(c.get("start_sec")) or 0.0) <= timestamp_sec <= (_num(c.get("end_sec")) or 0.0)
        ),
        None,
    )
    if chosen is None:
        preceding = [c for c in chapters if (_num(c.get("start_sec")) or 0.0) <= timestamp_sec]
        chosen = max(preceding, key=lambda c: _num(c.get("start_sec")) or 0.0) if preceding else chapters[0]

    return {
        **chosen,
        "files_and_syntax": course_context.get("files_and_syntax") or [],
        "environments": course_context.get("environments") or [],
    }


CLI_CMD_PREFIXES = (
    "conda ",
    "python ",
    "python3 ",
    "pip ",
    "git ",
    "cd ",
    "ls ",
    "dir ",
    "mkdir ",
    "pytest ",
    "npm ",
    "uv ",
    "sqlite3 ",
    "ffmpeg ",
    "curl ",
    "ssh ",
    "activate ",
)


def _sanitize_cmd(raw_cmd: str, kind: str = "", app_name: str = "") -> str:
    """Keep runnable terminal commands concise and reject form values, cells, or file dumps."""
    txt = str(raw_cmd or "").strip()
    if not txt:
        return ""
    fk = kind.upper().strip()
    is_term = fk == "TERMINAL" or any(tok in app_name.lower() for tok in TERMINAL_APP_TOKENS)
    is_cli = txt.lstrip().lower().startswith(CLI_CMD_PREFIXES) or bool(re.search(r"\s--?[a-zA-Z]", txt))
    is_legacy_cmd = fk == "GUI_DEMO" and "\n" not in txt and len(txt) <= 80
    if not (is_term or is_cli or is_legacy_cmd):
        return ""
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Reject requirements.txt / pip-freeze dumps (multiple lines containing ==)
    if sum(1 for ln in lines if "==" in ln) >= 2:
        return ""
    # Reject slide bullets (a. Open..., b. Rules...)
    if fk in ("SLIDE", "SLIDE_ANNOTATED", "OTHER") or any(re.match(r"^[a-d]\.\s+", ln, re.IGNORECASE) for ln in lines):
        return ""

    if is_term:
        cleaned: list[str] = []
        for ln in lines:
            stripped = re.sub(r"^(?:\([^)]+\)\s*)?(?:[A-Za-z]:\\[^>]*|[^$>]+)>\s*", "", ln).strip()
            if not stripped or re.match(r"^[A-Za-z]:\\?$", stripped):
                continue
            cleaned.append(stripped)
            if len(cleaned) == 2:
                break
        joined = "\n".join(cleaned).strip()
        return joined if len(joined) <= 140 else joined[:140].rstrip()

    if len(lines) > 1 or len(txt) > 120:
        return ""
    return txt


def transpose_cached_marks(rec: dict[str, Any]) -> dict[str, Any]:
    """Flip x<->y and w<->h on already-normalized marks and hotspot.target from xyxy->yxyx caches."""
    out = dict(rec)
    fk = str(out.get("kind") or "").upper().strip()
    app_lbl = str(out.get("app_or_topic") or out.get("app_name") or "").lower()
    is_terminal_app = fk == "TERMINAL" or any(tok in app_lbl for tok in TERMINAL_APP_TOKENS)
    new_marks: list[dict[str, Any]] = []
    for m in out.get("marks") or []:
        if not isinstance(m, dict):
            continue
        mk = dict(m)
        k = mk.get("kind")
        if is_terminal_app and k == "click":
            continue
        if k in ("box", "type", "highlight") and all(key in mk for key in ("x", "y", "w", "h")):
            mk["x"], mk["y"], mk["w"], mk["h"] = mk["y"], mk["x"], mk["h"], mk["w"]
        elif k in ("click", "circle") and "x" in mk and "y" in mk:
            mk["x"], mk["y"] = mk["y"], mk["x"]
            if k == "circle" and "r" in mk:
                mk["r"] = round(_clamp(float(mk["r"]), 16.0, 36.0), 1)
                mk["x"] = round(_clamp(float(mk["x"]), EDGE_MIN + float(mk["r"]), EDGE_MAX - float(mk["r"])), 1)
                mk["y"] = round(_clamp(float(mk["y"]), EDGE_MIN + float(mk["r"]), EDGE_MAX - float(mk["r"])), 1)
        elif k == "arrow" and isinstance(mk.get("from"), list) and isinstance(mk.get("to"), list):
            if len(mk["from"]) == 2 and len(mk["to"]) == 2:
                mk["from"] = [mk["from"][1], mk["from"][0]]
                mk["to"] = [mk["to"][1], mk["to"][0]]
        new_marks.append(mk)
    out["marks"] = new_marks

    hs = out.get("hotspot")
    if isinstance(hs, dict) and isinstance(hs.get("target"), list) and len(hs["target"]) == 4:
        tx, ty, tw, th = hs["target"]
        out["hotspot"] = {**hs, "target": [ty, tx, th, tw]}
    return out


def build_vlm_keyframe_prompt(
    nearby_text: str,
    has_prev: bool = False,
    compact: bool = False,
    *,
    source_video: str = "",
    timestamp_sec: float | None = None,
    chapter_context: dict[str, Any] | None = None,
    box_order: str = "yxyx",
) -> str:
    """Build the shared grounded VLM perception prompt for Gemini, Colab runner, and notebook."""
    frame_note = (
        "Image 1 is the previous screen state; Image 2 is the new state. "
        "Compare them carefully and place marks on Image 2 only. "
        if has_prev
        else ""
    )
    max_marks = 2 if compact else 4
    box_fmt = "[xmin, ymin, xmax, ymax]" if box_order == "xyxy" else "[ymin, xmin, ymax, xmax]"
    ctx_lines: list[str] = []
    if source_video or timestamp_sec is not None:
        ts_part = f" @ {_format_ts(timestamp_sec)}" if timestamp_sec is not None else ""
        ctx_lines.append(f"Video: {source_video or 'lesson'}{ts_part}")
    ch_mode = None
    if isinstance(chapter_context, dict):
        ch_mode = str(chapter_context.get("mode") or "").strip() or None
        ch_title = str(chapter_context.get("title") or "").strip()
        ch_brief = str(chapter_context.get("brief") or "").strip()
        if ch_title or ch_mode:
            ctx_lines.append(f"Chapter ({ch_mode or 'general'}): {ch_title} — {ch_brief[:160]}".strip(" —"))
        files = [
            f"{f.get('name')}({f.get('role')})"
            for f in (chapter_context.get("files_and_syntax") or [])[:4]
            if isinstance(f, dict) and f.get("name")
        ]
        envs = [
            str(e.get("canonical_cmd") or "")
            for e in (chapter_context.get("environments") or [])[:3]
            if isinstance(e, dict) and e.get("canonical_cmd")
        ]
        if files:
            ctx_lines.append("Files: " + ", ".join(files))
        if envs:
            ctx_lines.append("Canonical envs: " + ", ".join(envs))
    ctx_block = ("\n".join(ctx_lines) + "\n") if ctx_lines else ""

    include_hotspot = (not compact) and (ch_mode is None or ch_mode == "student_workflow")
    hotspot_line = (
        f'  "hotspot": {{"q": "Click where...", "box_2d": {box_fmt}, "ok": "...", "hint": "..."}} or null,\n'
        if include_hotspot
        else ""
    )
    return (
        f"{frame_note}"
        f"{ctx_block}"
        "Observe what is visually shown and return valid JSON only with these keys:\n"
        "{\n"
        '  "kind": "GUI_ACTION" | "GUI_INSPECTION" | "TERMINAL" | "WHITEBOARD" | "SLIDE_ANNOTATED" | "SLIDE" | "OTHER",\n'
        '  "app_or_topic": "<concise app/window name or whiteboard topic>",\n'
        '  "observed_change": "<neutral factual description of what is shown or changed; <=28 words>",\n'
        '  "lecturer_explanation": "<1 sentence explaining WHY based strictly on the spoken transcript at this timestamp; empty string if transcript does not explain this screen>",\n'
        '  "ocr_cmd_or_values": "<single runnable terminal command or short cell/equation <=100 chars; NEVER dump full files or package lists>",\n'
        '  "is_presenter_local": false,\n'
        f'  "marks": [{{"kind": "box"|"circle"|"click"|"type"|"highlight"|"arrow", "label": "<short factual label>", '
        f'"box_2d": {box_fmt}, "value": "<optional>", "role": "v"|"c"|"r"|"k"|"g"|"a"}}],\n'
        f"{hotspot_line}"
        "}\n"
        f"Rules: Put 0-{max_marks} tight 0..1000 marks directly on the active button, cell, text, or equation "
        "(never empty background; keep coordinates inside [12, 988]; for arrow use from:[x,y], to:[x,y]). "
        "Prefer box/highlight for UI rows, files, cells, and terminal lines; only use click on actual clickable buttons/menus (never on a terminal window). "
        "Classify remote-desktop chrome (AnyDesk/TeamViewer), Zoom/Meet overlays, Windows Start Menu, empty Desktop, or Browser New Tab as kind='OTHER'. "
        "Set app_or_topic strictly to the actual foreground window visible in Image 2 (never claim an app from the transcript is open if Image 2 still shows PowerPoint or another window), and never place marks on a webcam video overlay. "
        "Never guess or assume an explanation — only state in lecturer_explanation what the lecturer actually says in the spoken context for this screen. "
        "Do NOT invent instructions to create or edit a file unless the transcript explicitly says students must create/edit it. "
        "Set is_presenter_local=true if paths/conda envs look specific to the presenter's machine.\n"
        f"Spoken context:\n{nearby_text[:1600]}"
    )


def _salvage_json_fields(raw_text: str) -> dict[str, Any]:
    """Extract string/bool fields from truncated JSON without leaking raw braces or code fences."""
    out: dict[str, Any] = {}
    str_keys = (
        "kind",
        "app_or_topic",
        "topic",
        "app_name",
        "action_title",
        "observed_change",
        "summary",
        "details",
        "ocr_cmd_or_values",
        "cmd",
        "key_concept",
        "trap",
    )
    for key in str_keys:
        m = re.search(rf'"{key}"\s*:\s*"((?:\\.|[^"\\])*)"', raw_text, re.DOTALL)
        if m:
            val = m.group(1).replace('\\"', '"').replace("\\n", "\n").strip()
            if val:
                out[key] = val
    m_loc = re.search(r'"is_presenter_local"\s*:\s*(true|false)', raw_text, re.IGNORECASE)
    if m_loc:
        out["is_presenter_local"] = m_loc.group(1).lower() == "true"
    return out


def parse_vlm_response(raw_text: str, *, box_order: str = "yxyx") -> dict[str, Any]:
    """Parse structured JSON (perception or legacy schema, or fallback text) from VLM output."""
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
            observed = str(data.get("observed_change") or "").strip()
            ocr_cmd = str(data.get("ocr_cmd_or_values") or "").strip()
            summary = str(data.get("summary") or observed).strip()
            details = str(
                data.get("details")
                or data.get("instructions")
                or data.get("transcription")
                or observed
                or summary
            ).strip()
            app_lbl = str(data.get("app_or_topic") or data.get("topic") or data.get("app_name") or "").strip()
            cmd = _sanitize_cmd(str(data.get("cmd") or ocr_cmd).strip(), kind, app_lbl)
            return {
                "kind": kind,
                "app_or_topic": app_lbl,
                "action_title": str(data.get("action_title") or "").strip(),
                "observed_change": observed or details,
                "lecturer_explanation": str(data.get("lecturer_explanation") or "").strip(),
                "ocr_cmd_or_values": ocr_cmd or cmd,
                "is_presenter_local": bool(data.get("is_presenter_local", False)),
                "summary": summary,
                "details": details,
                "key_concept": str(data.get("key_concept") or "").strip(),
                "cmd": cmd,
                "trap": str(data.get("trap") or "").strip(),
                "marks": normalize_marks(data.get("marks"), box_order=box_order, frame_kind=kind, app_name=app_lbl),
                "hotspot": normalize_hotspot(data.get("hotspot"), box_order=box_order),
                "check": normalize_check(data.get("check")),
            }
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    salvaged = _salvage_json_fields(cleaned)
    if salvaged:
        raw_kind = str(salvaged.get("kind") or "OTHER").upper().strip()
        kind = raw_kind if raw_kind in VALID_KINDS else "OTHER"
        observed = str(salvaged.get("observed_change") or salvaged.get("summary") or "").strip()
        details = str(salvaged.get("details") or observed).strip()
        cmd = _sanitize_cmd(str(salvaged.get("cmd") or salvaged.get("ocr_cmd_or_values") or "").strip(), kind)
        return {
            "kind": kind,
            "app_or_topic": str(salvaged.get("app_or_topic") or salvaged.get("topic") or salvaged.get("app_name") or "").strip(),
            "action_title": str(salvaged.get("action_title") or "").strip(),
            "observed_change": observed,
            "ocr_cmd_or_values": cmd,
            "is_presenter_local": bool(salvaged.get("is_presenter_local", False)),
            "summary": str(salvaged.get("summary") or observed).strip(),
            "details": details,
            "key_concept": str(salvaged.get("key_concept") or "").strip(),
            "cmd": cmd,
            "trap": str(salvaged.get("trap") or "").strip(),
            "marks": [],
            "hotspot": None,
            "check": None,
        }

    fields: dict[str, str] = {}
    for ln in cleaned.splitlines():
        m = re.match(
            r"^\s*(kind|app_or_topic|topic|app_name|action_title|observed_change|ocr_cmd_or_values|summary|details|key_concept|cmd|trap)\s*:\s*(.+)$",
            ln,
            re.IGNORECASE,
        )
        if m:
            fields[m.group(1).lower()] = m.group(2).strip().strip('"')

    upper = cleaned.upper()
    raw_kind = fields.get("kind", "").upper()
    if raw_kind in VALID_KINDS:
        kind = raw_kind
    else:
        kind = next((k for k in ("GUI_ACTION", "GUI_INSPECTION", "GUI_DEMO", "TERMINAL", "WHITEBOARD", "SLIDE_ANNOTATED", "SLIDE") if k in upper), "OTHER")

    looks_like_json = cleaned.lstrip().startswith(("```", "{"))
    first_line = next(
        (ln.strip() for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith(("```", "{", "}"))),
        "",
    )
    observed = fields.get("observed_change") or fields.get("summary") or ("" if looks_like_json else first_line[:160])
    details = fields.get("details") or fields.get("observed_change") or ("" if looks_like_json else cleaned)
    cmd = _sanitize_cmd(fields.get("cmd") or fields.get("ocr_cmd_or_values") or "", kind)
    return {
        "kind": "OTHER" if (looks_like_json and not observed and not details) else kind,
        "app_or_topic": fields.get("app_or_topic") or fields.get("topic") or fields.get("app_name") or ("Classroom App" if kind in GUI_KINDS else "Whiteboard"),
        "action_title": fields.get("action_title") or "",
        "observed_change": observed,
        "lecturer_explanation": "",
        "ocr_cmd_or_values": cmd,
        "is_presenter_local": False,
        "summary": fields.get("summary") or observed,
        "details": details,
        "key_concept": fields.get("key_concept") or "",
        "cmd": cmd,
        "trap": fields.get("trap") or "",
        "marks": [],
        "hotspot": None,
        "check": None,
    }


def vlm_records_to_events(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert parsed VLM keyframe records (perception or legacy) into (gui_steps, whiteboards)."""
    gui_steps: list[dict[str, Any]] = []
    whiteboards: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        kind = str(rec.get("kind") or "OTHER").upper().strip()
        observed = str(rec.get("observed_change") or "").strip()
        if kind in GUI_KINDS:
            gui_steps.append({
                "source_video": rec.get("source_video", "lesson.mp4"),
                "timestamp_sec": float(rec.get("timestamp_sec") or 0.0),
                "kind": kind,
                "app_name": rec.get("app_or_topic") or rec.get("app_name") or "Classroom App",
                "action_title": rec.get("action_title") or "",
                "observed_change": observed,
                "lecturer_explanation": str(rec.get("lecturer_explanation") or "").strip(),
                "instructions": rec.get("details") or rec.get("instructions") or observed or rec.get("summary") or "",
                "summary": rec.get("summary") or observed,
                "key_concept": rec.get("key_concept") or "",
                "cmd": rec.get("cmd") or rec.get("ocr_cmd_or_values") or "",
                "is_presenter_local": bool(rec.get("is_presenter_local", False)),
                "trap": rec.get("trap") or "",
                "marks": rec.get("marks") or [],
                "hotspot": rec.get("hotspot"),
                "check": rec.get("check"),
                "image_path": rec.get("image_path", ""),
            })
        elif kind in BOARD_KINDS:
            whiteboards.append({
                "source_video": rec.get("source_video", "lesson.mp4"),
                "timestamp_sec": float(rec.get("timestamp_sec") or 0.0),
                "kind": kind,
                "topic": rec.get("app_or_topic") or rec.get("topic") or ("Annotated Slide" if kind == "SLIDE_ANNOTATED" else "Whiteboard"),
                "action_title": rec.get("action_title") or "",
                "observed_change": observed,
                "lecturer_explanation": str(rec.get("lecturer_explanation") or "").strip(),
                "transcription": rec.get("details") or rec.get("transcription") or observed or rec.get("summary") or "",
                "summary": rec.get("summary") or observed,
                "key_concept": rec.get("key_concept") or "",
                "is_presenter_local": bool(rec.get("is_presenter_local", False)),
                "trap": rec.get("trap") or "",
                "marks": rec.get("marks") or [],
                "hotspot": rec.get("hotspot"),
                "check": rec.get("check"),
                "image_path": rec.get("image_path", ""),
            })
    return gui_steps, whiteboards


def _short_label(raw: str | None, fallback: str) -> str:
    txt = re.sub(r"\s+", " ", (raw or "").strip())
    if not txt or txt.lower() in {"whiteboard", "classroom app", "app", "other"}:
        return fallback[:18]
    if len(txt) <= 18:
        return txt
    cut = txt[:18].rsplit(" ", 1)[0].strip()
    return (cut or txt[:18]).rstrip(" ·:-")


def _build_station_from_bucket(
    video_name: str,
    stem: str,
    start_t: float,
    end_t: float,
    b: dict[str, list[dict[str, Any]]],
    station_idx: int,
    chapter: dict[str, Any] | None = None,
) -> dict[str, Any]:
    span_label = f"{_format_ts(start_t)}-{_format_ts(end_t)}"
    # Prefer action/terminal steps over passive inspection when picking lead GUI step
    lead_gui = next(
        (g for g in b["gui_steps"] if str(g.get("kind") or "").upper() != "GUI_INSPECTION"),
        b["gui_steps"][0] if b["gui_steps"] else None,
    )
    lead_wb = b["whiteboards"][0] if b["whiteboards"] else None
    lead_quote = b["verbatim"][0]["text"] if b["verbatim"] else ""
    events = [*b["gui_steps"], *b["whiteboards"]]

    ch_title = str(chapter.get("title") or "").strip() if chapter else ""
    ch_brief = str(chapter.get("brief") or "").strip() if chapter else ""
    ch_mode = str(chapter.get("mode") or "").strip() if chapter else ""

    topic = (
        ch_title
        or (lead_gui.get("action_title") if lead_gui else None)
        or (lead_wb.get("action_title") if lead_wb else None)
        or (lead_wb.get("topic") if lead_wb else None)
        or (lead_gui.get("app_name") if lead_gui else None)
        or f"{stem} ({span_label})"
    )
    bigidea = (
        ch_brief
        or (lead_gui.get("summary") if lead_gui else None)
        or (lead_wb.get("summary") if lead_wb else None)
        or (lead_wb.get("transcription") if lead_wb else None)
        or (lead_gui.get("instructions") if lead_gui else None)
        or lead_quote
        or f"Walkthrough and lecture notes from {stem} during {span_label}."
    )
    term = (
        (lead_wb.get("key_concept") if lead_wb else None)
        or (lead_gui.get("key_concept") if lead_gui else None)
        or ch_title
        or (lead_wb.get("topic") if lead_wb else None)
        or topic
    )
    term_desc = (
        (lead_wb.get("summary") if lead_wb else None)
        or (lead_gui.get("summary") if lead_gui else None)
        or ch_brief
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
        ch_title
        or (lead_gui.get("key_concept") if lead_gui else None)
        or (lead_wb.get("key_concept") if lead_wb else None)
        or (lead_gui.get("action_title") if lead_gui else None)
        or (lead_wb.get("topic") if lead_wb else None)
    )
    short = _short_label(short_cand, f"Part {station_idx} · {_format_ts(start_t)}")

    stn: dict[str, Any] = {
        "short": short,
        "title": str(topic)[:90],
        "source_video": video_name,
        "session_label": stem,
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
    }
    if ch_mode:
        stn["mode"] = ch_mode
    return stn


def _chunk_video_events(
    video_name: str,
    transcripts: list[dict[str, Any]],
    gui_steps: list[dict[str, Any]],
    whiteboards: list[dict[str, Any]],
    max_stations: int = 7,
    target_window_sec: float = 1200.0,
    chapters: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Split one lecture video into Pass 0 semantic chapters or chronological buckets."""
    stem = re.sub(r"\.[^.]+$", "", video_name)
    valid_chapters = [c for c in (chapters or []) if isinstance(c, dict)]
    active_chapters = [c for c in valid_chapters if not c.get("skip_vlm")] or valid_chapters
    if active_chapters:
        active_chapters.sort(key=lambda c: float(c.get("start_sec", 0.0)))
        while len(active_chapters) > max_stations:
            # Merge the two shortest adjacent chapters to stay within Metro's station cap
            best_i = min(
                range(len(active_chapters) - 1),
                key=lambda i: (float(active_chapters[i + 1].get("end_sec", 0.0)) - float(active_chapters[i].get("start_sec", 0.0))),
            )
            a, b_ch = active_chapters[best_i], active_chapters[best_i + 1]
            merged = {
                **a,
                "end_sec": max(float(a.get("end_sec", 0.0)), float(b_ch.get("end_sec", 0.0))),
                "title": f"{a.get('title', '')} & {b_ch.get('title', '')}".strip(" &")[:90],
                "brief": f"{a.get('brief', '')} {b_ch.get('brief', '')}".strip(),
            }
            active_chapters[best_i : best_i + 2] = [merged]

        ch_buckets: list[dict[str, list[dict[str, Any]]]] = [
            {"verbatim": [], "gui_steps": [], "whiteboards": []} for _ in active_chapters
        ]

        def _ch_idx(ts: float) -> int:
            for i, c in enumerate(active_chapters):
                if float(c.get("start_sec", 0.0)) <= ts <= float(c.get("end_sec", 0.0)):
                    return i
            return min(
                range(len(active_chapters)),
                key=lambda i: min(
                    abs(ts - float(active_chapters[i].get("start_sec", 0.0))),
                    abs(ts - float(active_chapters[i].get("end_sec", 0.0))),
                ),
            )

        for seg in transcripts:
            ch_buckets[_ch_idx(float(seg.get("start_sec", 0.0)))]["verbatim"].append(seg)
        for gui in gui_steps:
            ch_buckets[_ch_idx(float(gui.get("timestamp_sec", 0.0)))]["gui_steps"].append(gui)
        for wb in whiteboards:
            ch_buckets[_ch_idx(float(wb.get("timestamp_sec", 0.0)))]["whiteboards"].append(wb)

        stations: list[dict[str, Any]] = []
        for ch, b in zip(active_chapters, ch_buckets):
            if not (b["verbatim"] or b["gui_steps"] or b["whiteboards"]):
                continue
            stations.append(
                _build_station_from_bucket(
                    video_name,
                    stem,
                    float(ch.get("start_sec", 0.0)),
                    float(ch.get("end_sec", 0.0)),
                    b,
                    len(stations) + 1,
                    chapter=ch,
                )
            )
        if stations:
            return stations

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

    stations = []
    for idx, b in enumerate(buckets):
        if not (b["verbatim"] or b["gui_steps"] or b["whiteboards"]):
            continue
        start_t = idx * window_sec
        end_t = min((idx + 1) * window_sec, max_ts or (idx + 1) * window_sec)
        stations.append(_build_station_from_bucket(video_name, stem, start_t, end_t, b, len(stations) + 1))
    return stations


def build_course_bundle(
    course_title: str,
    course_slug: str,
    slides: list[dict[str, Any]],
    transcript_segments: list[dict[str, Any]],
    gui_steps: list[dict[str, Any]],
    whiteboards: list[dict[str, Any]],
    course_context: dict[str, Any] | None = None,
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
    ctx_videos = (course_context or {}).get("videos") if isinstance(course_context, dict) else {}

    def _chapters_for(v_name: str) -> list[dict[str, Any]] | None:
        if isinstance(ctx_videos, dict) and isinstance(ctx_videos.get(v_name), dict):
            return ctx_videos[v_name].get("chapters")
        return None

    remaining_slots = max(1, 6 - len(modules))
    if len(videos) <= remaining_slots:
        for v_name in videos:
            v_segs = [s for s in transcript_segments if s.get("source_video") == v_name]
            v_gui = [g for g in gui_steps if g.get("source_video") == v_name]
            v_wb = [w for w in whiteboards if w.get("source_video") == v_name]
            stations = _chunk_video_events(v_name, v_segs, v_gui, v_wb, max_stations=7, chapters=_chapters_for(v_name))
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
                batch_stations.extend(
                    _chunk_video_events(v_name, v_segs, v_gui, v_wb, max_stations=per_video_cap, chapters=_chapters_for(v_name))
                )
            if batch_stations:
                first_stem = re.sub(r"\.[^.]+$", "", batch[0])[:14]
                last_stem = re.sub(r"\.[^.]+$", "", batch[-1])[:14]
                mod_name = first_stem if len(batch) == 1 else f"{first_stem}..{last_stem}"
                modules.append({"name": mod_name[:32], "stations": batch_stations[:7]})

    bundle: dict[str, Any] = {
        "course_title": course_title,
        "course_slug": course_slug,
        "modules": modules,
        "slides": slides,
        "transcript_segments": transcript_segments,
        "gui_steps": gui_steps,
        "whiteboards": whiteboards,
    }
    if isinstance(course_context, dict):
        envs = course_context.get("environments") or []
        files = course_context.get("files_and_syntax") or []
        if envs or files:
            bundle["course_reference"] = {"environments": envs, "files_and_syntax": files}
    return bundle
