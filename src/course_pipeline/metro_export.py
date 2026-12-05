"""Export extracted Course Knowledge Bundle into a Metro Engine v2.0+ Walkthrough guide."""
from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path
from typing import Any

from course_pipeline.bundle_builder import _format_ts, _sanitize_cmd, normalize_check, normalize_hotspot, normalize_marks
from course_pipeline.ocr_grounding import frame_matches_ocr, verify_and_snap_marks

LINE_PALETTE = ["#1b79cd", "#cf450e", "#29823b", "#7048e8", "#a61e4d", "#b35c00"]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "course-guide"


def _short_sentence(text: str, max_words: int = 28) -> str:
    words = text.strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


def _trim_words(text: str, max_chars: int) -> str:
    txt = re.sub(r"\s+", " ", str(text or "").strip())
    if len(txt) <= max_chars:
        return txt
    cut = txt[: max(1, max_chars - 1)].rsplit(" ", 1)[0].strip()
    return ((cut or txt[: max(1, max_chars - 1)]).rstrip(" ,;:-")) + "…"


NOISE_APP_TOKENS = (
    "anydesk",
    "teamviewer",
    "start menu",
    "taskbar",
    "browser new tab",
    "new tab",
    "zoom meeting",
    "desktop",
    "windows command processor",
    "user account control",
    "verified publisher",
)


def _is_noise_event(ev: dict[str, Any]) -> bool:
    app = str(ev.get("app_name") or ev.get("topic") or "").strip().lower()
    if any(tok in app for tok in NOISE_APP_TOKENS):
        return True
    obs = str(ev.get("observed_change") or ev.get("instructions") or ev.get("summary") or "").strip().lower()
    return any(
        p in obs
        for p in (
            "switched to the 'file' tab in powerpoint",
            "opened start menu",
            "in the start menu",
            "start menu",
            "address bar",
            "allow this app to make changes",
            "verified publisher",
        )
    )


def _curate_visual_events(
    visual_events: list[tuple[str, dict[str, Any]]],
    max_steps: int = 14,
) -> list[tuple[str, dict[str, Any]]]:
    """Filter broken JSON/empty/OS-noise events and select up to max_steps representative chronological frames."""
    clean: list[tuple[str, dict[str, Any]]] = []
    for ev_mode, ev in visual_events:
        raw_txt = str(
            ev.get("instructions")
            or ev.get("transcription")
            or ev.get("observed_change")
            or ev.get("summary")
            or ""
        ).strip()
        if not raw_txt or "```json" in raw_txt or raw_txt.startswith("{"):
            continue
        clean.append((ev_mode, ev))

    non_noise = [(m, e) for m, e in clean if not _is_noise_event(e)]
    if non_noise:
        clean = non_noise

    if len(clean) <= max_steps:
        return clean

    # Always include evenly spaced anchors, then fill remaining budget with highest-signal steps
    anchor_step = (len(clean) - 1) / max(1, max_steps // 2 - 1)
    chosen = {round(i * anchor_step) for i in range(max_steps // 2)}
    scored: list[tuple[int, int]] = []
    prev_sig = ("", "")
    for idx, (_mode, ev) in enumerate(clean):
        sig = (str(ev.get("kind") or ""), str(ev.get("app_name") or ev.get("topic") or ""))
        score = 0
        if ev.get("marks"):
            score += 3
        if _sanitize_cmd(str(ev.get("cmd") or ""), str(ev.get("kind") or "")):
            score += 2
        if sig != prev_sig:
            score += 2
        prev_sig = sig
        scored.append((score, idx))

    for _score, idx in sorted(scored, key=lambda x: (-x[0], x[1])):
        if len(chosen) >= max_steps:
            break
        chosen.add(idx)
    return [clean[i] for i in sorted(chosen)]


def _strip_video_ext(name: str) -> str:
    return re.sub(r"\.(mp4|mkv|mov|webm|avi|m4v)$", "", name.strip(), flags=re.IGNORECASE)


def _station_session_info(stn: dict[str, Any]) -> tuple[str, str]:
    """Return (session_label, source_videos_csv) for a station from explicit fields or its video events."""
    explicit_video = str(stn.get("source_video") or "").strip()
    explicit_label = str(stn.get("session_label") or "").strip()
    if explicit_label or explicit_video:
        label = explicit_label or _strip_video_ext(explicit_video)
        raw = explicit_video or explicit_label
        return label, raw

    seen: dict[str, None] = {}
    for ev in (*stn.get("gui_steps", []), *stn.get("whiteboards", []), *stn.get("verbatim", [])):
        sv = str(ev.get("source_video") or "").strip()
        if sv:
            seen.setdefault(sv, None)
    if not seen:
        return "", ""
    videos = list(seen.keys())
    labels = [_strip_video_ext(v) for v in videos]
    return ", ".join(labels), ", ".join(videos)


def _export_frame_asset(
    src_path: str | None,
    assets_dir: Path,
    prefix: str,
    counter: list[int],
    cache: dict[str, tuple[str, int, int]],
    max_width: int = 1280,
    quality: int = 82,
) -> tuple[str, int, int] | None:
    """Convert and resize frame image to WebP (<= max_width), deduplicating by resolved path."""
    if not src_path:
        return None
    src = Path(src_path)
    if not src.is_file():
        return None
    key = str(src.resolve())
    if key in cache:
        return cache[key]

    assets_dir.mkdir(parents=True, exist_ok=True)
    idx = counter[0]
    counter[0] += 1
    webp_name = f"{prefix}-{idx:03d}.webp"
    webp_dest = assets_dir / webp_name

    try:
        from PIL import Image

        with Image.open(src) as im:
            w, h = im.size
            if w > max_width:
                nh = max(1, round(h * (max_width / w)))
                im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
                w, h = im.size
            if im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGB")
            im.save(webp_dest, format="WEBP", quality=quality, method=4)
        res = (f"assets/{webp_name}", w, h)
        cache[key] = res
        return res
    except Exception:
        pass

    try:
        import cv2

        img = cv2.imread(str(src))
        if img is not None:
            h, w = img.shape[:2]
            if w > max_width:
                nh = max(1, round(h * (max_width / w)))
                img = cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]
            if cv2.imwrite(str(webp_dest), img, [int(cv2.IMWRITE_WEBP_QUALITY), quality]):
                res = (f"assets/{webp_name}", w, h)
                cache[key] = res
                return res
    except Exception:
        pass

    fallback_name = f"{prefix}-{idx:03d}{src.suffix.lower() or '.png'}"
    shutil.copy2(src, assets_dir / fallback_name)
    res = (f"assets/{fallback_name}", 1280, 720)
    cache[key] = res
    return res


def _filter_grounded_marks(marks: list[dict[str, Any]], img_path: str | None) -> list[dict[str, Any]]:
    """Drop marks on webcam PiP overlays or flat blank patches (when image itself has real UI texture)."""
    if not marks or not img_path or not Path(img_path).is_file():
        return marks
    try:
        from PIL import Image, ImageStat

        with Image.open(img_path) as im:
            gray = im.convert("L")
            w, h = gray.size
            if ImageStat.Stat(gray).stddev[0] < 15.0:
                return marks
            kept: list[dict[str, Any]] = []
            for m in marks:
                k = m.get("kind")
                if k in ("box", "type", "highlight"):
                    x0, y0, mw, mh = float(m["x"]), float(m["y"]), float(m["w"]), float(m["h"])
                    cx, cy = x0 + mw / 2.0, y0 + mh / 2.0
                    px0, py0 = max(0, int(x0 * w / 1000.0)), max(0, int(y0 * h / 1000.0))
                    px1, py1 = min(w, max(px0 + 4, int((x0 + mw) * w / 1000.0))), min(h, max(py0 + 4, int((y0 + mh) * h / 1000.0)))
                elif k in ("click", "circle"):
                    cx, cy = float(m["x"]), float(m["y"])
                    pad = float(m.get("r", 25.0)) if k == "circle" else 25.0
                    px0, py0 = max(0, int((cx - pad) * w / 1000.0)), max(0, int((cy - pad) * h / 1000.0))
                    px1, py1 = min(w, max(px0 + 4, int((cx + pad) * w / 1000.0))), min(h, max(py0 + 4, int((cy + pad) * h / 1000.0)))
                else:
                    kept.append(m)
                    continue
                if (cx >= 830.0 and cy <= 165.0) or (cx <= 220.0 and cy <= 55.0):
                    continue
                crop_std = ImageStat.Stat(gray.crop((px0, py0, px1, py1))).stddev[0]
                if crop_std < 8.0:
                    continue
                kept.append(m)
            return kept
    except Exception:
        return marks


def _step_title_and_desc(
    ev: dict[str, Any],
    app_lbl: str,
    marks: list[dict[str, Any]],
    cmd_val: str,
) -> tuple[str, str]:
    """Build a short scannable header (t) distinct from the body description (d)."""
    raw_desc = str(
        ev.get("lecturer_explanation")
        or ev.get("instructions")
        or ev.get("transcription")
        or ev.get("observed_change")
        or ev.get("summary")
        or ""
    ).strip()
    lec_exp = str(ev.get("lecturer_explanation") or "").strip()
    obs_txt = str(ev.get("instructions") or ev.get("observed_change") or "").strip()
    if lec_exp and obs_txt and lec_exp != obs_txt and lec_exp.lower() not in obs_txt.lower():
        raw_desc = f"{obs_txt} — {lec_exp}"
    raw_desc = re.sub(r"^User\b", "Lecturer", raw_desc)
    if ev.get("is_presenter_local") and "local" not in raw_desc.lower() and "presenter" not in raw_desc.lower():
        raw_desc = f"{raw_desc} Note: presenter's local environment.".strip()
    desc_txt = _short_sentence(raw_desc or app_lbl, 30)

    ev_kind = str(ev.get("kind") or "").upper()
    short_app = _trim_words(app_lbl.split(" - ")[0].strip() or app_lbl, 24)
    ts_str = _format_ts(float(ev.get("timestamp_sec") or 0.0))

    act = str(ev.get("action_title") or "").strip()
    title = ""
    if act and not desc_txt.lower().startswith(act.lower()[:24]):
        title = _trim_words(act, 48)
    elif cmd_val:
        first_cmd = cmd_val.splitlines()[0].strip()
        if ev.get("is_presenter_local") and first_cmd.lower().startswith("cd "):
            title = "Navigate to working directory"
        else:
            title = _trim_words(f"Run {first_cmd}", 48)
    else:
        lbl = next(
            (str(m.get("label") or "").strip() for m in marks if str(m.get("label") or "").strip() and str(m.get("label") or "").strip().lower() != "typed command"),
            "",
        )
        if lbl:
            if ev_kind == "GUI_INSPECTION":
                lbl = re.sub(r"^(?:Click(?:ed)?\s+(?:on|to|the)?\s*)", "", lbl, flags=re.IGNORECASE).strip() or lbl
            title = _trim_words(lbl, 46)
        else:
            q_m = re.search(r"'([^']{3,36})'", raw_desc)
            if q_m:
                target = q_m.group(1).strip()
                title = _trim_words(f"Inspect {target}" if ev_kind == "GUI_INSPECTION" else f"{short_app}: {target}", 48)
            else:
                title = f"{short_app} · {ts_str}"

    if not title or desc_txt.startswith(title.rstrip("…")):
        title = f"{short_app} · {ts_str}"
    return title, desc_txt


def _compute_auto_zoom(marks: list[dict[str, Any]]) -> list[int] | None:
    """Compute a padded [x, y, w, h] zoom box when marks cluster within <68% of the frame."""
    xs: list[float] = []
    ys: list[float] = []
    for m in marks:
        k = m.get("kind")
        if k in ("box", "type", "highlight"):
            xs.extend((float(m["x"]), float(m["x"]) + float(m["w"])))
            ys.extend((float(m["y"]), float(m["y"]) + float(m["h"])))
        elif k == "circle":
            r = float(m["r"])
            xs.extend((float(m["x"]) - r, float(m["x"]) + r))
            ys.extend((float(m["y"]) - r, float(m["y"]) + r))
        elif k == "click":
            xs.extend((float(m["x"]) - 40.0, float(m["x"]) + 40.0))
            ys.extend((float(m["y"]) - 40.0, float(m["y"]) + 40.0))
        elif k == "arrow":
            xs.extend((float(m["from"][0]), float(m["to"][0])))
            ys.extend((float(m["from"][1]), float(m["to"][1])))
    if not xs or not ys:
        return None
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_w, span_h = max_x - min_x, max_y - min_y
    if span_w >= 680 or span_h >= 680:
        return None
    pad_x = max(70.0, span_w * 0.20)
    pad_y_top = max(95.0, span_h * 0.28)
    pad_y_bot = max(60.0, span_h * 0.18)
    zw = min(1000.0, max(540.0, (max_x + pad_x) - (min_x - pad_x)))
    zh = min(1000.0, max(380.0, (max_y + pad_y_bot) - (min_y - pad_y_top)))
    zx = max(0.0, min(min_x - pad_x, 1000.0 - zw))
    zy = max(0.0, min(min_y - pad_y_top, 1000.0 - zh))
    return [round(zx), round(zy), round(zw), round(zh)]


def _domain_check(
    stn: dict[str, Any],
    sibling_descs: list[str],
) -> dict[str, str]:
    """Return a real domain micro-check (never meta-filler about slides or Exam Depth)."""
    existing = normalize_check(stn.get("check"))
    if existing:
        return existing

    term = str(stn.get("term") or stn.get("title") or "this step").strip()
    term_desc = _short_sentence(str(stn.get("term_desc") or stn.get("bigidea") or f"Applies {term}."), 22)
    wrong = next(
        (_short_sentence(d, 20) for d in sibling_descs if d and d.strip().lower() != term_desc.lower()),
        f"Skips {term} and leaves the default configuration unchanged.",
    )
    return {
        "q": f"What does {term} accomplish in this step?",
        "correct": term_desc,
        "wrong": wrong,
        "why_ok": f"Yes — {term}: {term_desc}",
        "why_wrong": f"Not quite — {term} actually does this: {term_desc}",
    }


def export_to_metro_guide(bundle: dict[str, Any], output_dir: str | Path) -> Path:
    """Write guide.json, content.html, quiz.json, flash.json, visuals.js, and assets/ for Metro Engine v2."""
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    assets_dir = dest / "assets"
    esc = html.escape

    title = bundle.get("course_title", "Course Study Guide")
    guide_id = _slugify(bundle.get("course_slug") or title)
    modules: list[dict[str, Any]] = bundle.get("modules") or []
    if not modules:
        modules = [{
            "name": "Lecture Materials",
            "stations": [{
                "short": "Core Lesson",
                "title": title,
                "bigidea": "Key ideas, GUI actions, whiteboard notes, and exact lecturer explanations.",
                "term": title,
                "term_desc": "Primary topic covered in the slides and lecture recordings.",
                "example": "Follow the walkthrough steps and notes below.",
                "traps": [],
                "check": None,
                "slides": bundle.get("slides", []),
                "gui_steps": bundle.get("gui_steps", []),
                "whiteboards": bundle.get("whiteboards", []),
                "verbatim": bundle.get("transcript_segments", []),
            }],
        }]

    all_descs = [
        str(s.get("term_desc") or s.get("bigidea") or "")
        for m in modules[:6]
        for s in (m.get("stations") or [])[:7]
    ]

    lines_cfg: dict[str, dict[str, str]] = {}
    sections_html: list[str] = []
    visuals_js_parts: list[str] = []
    quiz_items: list[dict[str, Any]] = []
    flash_items: list[dict[str, str]] = []
    cheat_bullets: list[str] = []
    asset_counter = [1]
    asset_cache: dict[str, tuple[str, int, int]] = {}

    for l_idx, mod in enumerate(modules[:6], start=1):
        line_key = str(l_idx)
        line_name = mod.get("name", f"Module {l_idx}")
        lines_cfg[line_key] = {"name": line_name, "color": LINE_PALETTE[(l_idx - 1) % len(LINE_PALETTE)]}

        stations = mod.get("stations") or []
        chapters_html: list[str] = []
        for s_idx, stn in enumerate(stations[:7], start=1):
            cid = f"c{l_idx}-{s_idx}"
            viz_id = f"k-{l_idx}-{s_idx}"
            mc_id = f"mc-{l_idx}-{s_idx}"
            short = str(stn.get("short") or f"Topic {s_idx}")[:18]
            st_title = str(stn.get("title") or short)
            bigidea = _short_sentence(str(stn.get("bigidea") or f"Understand {st_title} step by step."), 26)
            term = str(stn.get("term") or st_title)
            term_desc = _short_sentence(str(stn.get("term_desc") or f"Core concept from {line_name}."), 26)
            example = _short_sentence(str(stn.get("example") or f"Apply {term} as shown in {st_title}."), 24)

            gui_steps = stn.get("gui_steps", [])
            whiteboards = stn.get("whiteboards", [])
            slides = stn.get("slides", [])
            verbatim = stn.get("verbatim", [])
            session_label, session_videos = _station_session_info(stn)
            tag_label = session_label or line_name
            siblings = [d for d in all_descs if d != str(stn.get("term_desc") or "")]
            check = _domain_check(stn, siblings)

            # Build lead visual: Kit.gui / Kit.board when video captures exist, else Kit.flow from slides
            visual_events: list[tuple[str, dict[str, Any]]] = []
            for ev_mode, ev in [("gui", g) for g in gui_steps] + [("board", w) for w in whiteboards]:
                ev_copy = dict(ev)
                app_lbl = str(ev_copy.get("app_name") or ev_copy.get("topic") or ("GUI" if ev_mode == "gui" else "Whiteboard")).strip()
                if not frame_matches_ocr(ev_copy, ev_copy.get("image_path")):
                    continue
                ev_kind = str(ev_copy.get("kind") or "")
                ev_copy["marks"] = _filter_grounded_marks(
                    normalize_marks(ev_copy.get("marks"), frame_kind=ev_kind, app_name=app_lbl),
                    ev_copy.get("image_path"),
                )
                visual_events.append((ev_mode, ev_copy))
            visual_events.sort(key=lambda item: float(item[1].get("timestamp_sec", 0.0)))
            curated_events = _curate_visual_events(visual_events, max_steps=14)
            for _m, ev in curated_events:
                if ev.get("marks"):
                    ev["marks"] = verify_and_snap_marks(ev["marks"], ev.get("image_path"))

            frames_map: dict[str, dict[str, Any]] = {}
            frame_id_by_img: dict[str, str] = {}
            walk_steps: list[dict[str, Any]] = []
            has_hotspot = False

            for ev_mode, ev in curated_events:
                prefix = "gui" if ev_mode == "gui" else "board"
                exported = _export_frame_asset(ev.get("image_path"), assets_dir, prefix, asset_counter, asset_cache)
                if not exported:
                    continue
                rel_img, img_w, img_h = exported
                app_lbl = str(ev.get("app_name") or ev.get("topic") or ("GUI" if ev_mode == "gui" else "Whiteboard")).strip()
                if rel_img not in frame_id_by_img:
                    fid = f"f{len(frames_map) + 1}"
                    frame_id_by_img[rel_img] = fid
                    frames_map[fid] = {"img": rel_img, "w": img_w, "h": img_h, "app": app_lbl}
                else:
                    fid = frame_id_by_img[rel_img]

                ev_kind = str(ev.get("kind") or "")
                marks = ev.get("marks") or []
                cmd_val = _sanitize_cmd(str(ev.get("cmd") or ""), ev_kind, app_lbl)
                step_title, desc_txt = _step_title_and_desc(ev, app_lbl, marks, cmd_val)
                step_obj: dict[str, Any] = {
                    "frame": fid,
                    "t": step_title,
                    "d": desc_txt,
                    "marks": marks,
                }
                zoom = _compute_auto_zoom(marks)
                if zoom:
                    step_obj["zoom"] = zoom
                if cmd_val:
                    step_obj["cmd"] = cmd_val
                hs = normalize_hotspot(ev.get("hotspot"))
                if hs:
                    step_obj["hotspot"] = hs
                    has_hotspot = True
                walk_steps.append(step_obj)

            if walk_steps:
                if not has_hotspot:
                    walk_steps[0]["predict"] = {
                        "q": check["q"],
                        "o": [
                            [check["correct"], True, check["why_ok"]],
                            [check["wrong"], False, check["why_wrong"]],
                        ],
                    }
                kit_fn = "Kit.gui" if len(gui_steps) >= len(whiteboards) and gui_steps else "Kit.board"
                viz_spec = {
                    "alt": f"{'GUI walkthrough' if kit_fn == 'Kit.gui' else 'Whiteboard notes'} for {st_title}",
                    "frames": frames_map,
                    "steps": walk_steps,
                }
                visuals_js_parts.append(f"{kit_fn}({json.dumps(viz_id)}, {json.dumps(viz_spec, ensure_ascii=False)});")
                from_note = f" (from {session_label})" if session_label else ""
                lead_prompt = f"Step through the {'annotated screen captures' if kit_fn == 'Kit.gui' else 'whiteboard drawings'} for {st_title}{from_note}."
            else:
                slide_nodes = [
                    {
                        "t": str(sl.get("title") or f"Slide {sl.get('slide_number', i + 1)}")[:32],
                        "sub": _short_sentence(" ".join(sl.get("body_lines", [])[:1]) or "Deck slide", 8),
                    }
                    for i, sl in enumerate(slides[:4])
                ] or [{"t": term[:32], "sub": _short_sentence(term_desc, 8)}]
                flow_steps = [
                    {
                        "t": f"{i + 1}. {n['t']}",
                        "d": n["sub"],
                        "on": [i],
                        **(
                            {
                                "predict": {
                                    "q": check["q"],
                                    "o": [
                                        [check["correct"], True, check["why_ok"]],
                                        [check["wrong"], False, check["why_wrong"]],
                                    ],
                                }
                            }
                            if i == 0
                            else {}
                        ),
                    }
                    for i, n in enumerate(slide_nodes)
                ]
                viz_spec = {"alt": f"Concept sequence for {st_title}", "nodes": slide_nodes, "steps": flow_steps}
                visuals_js_parts.append(f"Kit.flow({json.dumps(viz_id)}, {json.dumps(viz_spec, ensure_ascii=False)});")
                lead_prompt = f"Step through the key ideas in {st_title}."

            depth_blocks: list[str] = []
            for sl in slides:
                exported = _export_frame_asset(sl.get("image_path"), assets_dir, "slide", asset_counter, asset_cache)
                img_tag = f'<p><img src="{esc(exported[0])}" alt="Slide {sl.get("slide_number", 1)}" style="max-width:100%"></p>' if exported else ""
                lines_txt = "<br>".join(esc(x) for x in sl.get("body_lines", []))
                notes_txt = f"<p><em>Speaker notes:</em> {esc(sl['speaker_notes'])}</p>" if sl.get("speaker_notes") else ""
                depth_blocks.append(
                    f"<h4>Slide {int(sl.get('slide_number', 1))}: {esc(sl.get('title', ''))}</h4>"
                    f"<p>{lines_txt}</p>{notes_txt}{img_tag}"
                )

            for gui in [ev for _, ev in curated_events if _ == "gui"]:
                exported = _export_frame_asset(gui.get("image_path"), assets_dir, "gui", asset_counter, asset_cache)
                img_tag = f'<p><img src="{esc(exported[0])}" alt="GUI at {gui.get("timestamp_sec", 0)}s" style="max-width:100%"></p>' if exported else ""
                cmd_clean = _sanitize_cmd(str(gui.get("cmd") or ""), str(gui.get("kind") or ""), str(gui.get("app_name") or ""))
                cmd_html = f"<p><code>{esc(cmd_clean)}</code></p>" if cmd_clean else ""
                src_vid = str(gui.get("source_video") or "").strip()
                src_part = f" · {esc(src_vid)}" if src_vid else ""
                instr = _short_sentence(str(gui.get("instructions") or gui.get("observed_change") or ""), 75)
                depth_blocks.append(
                    f"<h4>GUI Walkthrough ({esc(str(gui.get('app_name', 'App')))}{src_part} @ {gui.get('timestamp_sec', 0)}s)</h4>"
                    f"<p>{esc(instr)}</p>{cmd_html}{img_tag}"
                )

            for wb in whiteboards:
                exported = _export_frame_asset(wb.get("image_path"), assets_dir, "board", asset_counter, asset_cache)
                img_tag = f'<p><img src="{esc(exported[0])}" alt="Whiteboard at {wb.get("timestamp_sec", 0)}s" style="max-width:100%"></p>' if exported else ""
                src_vid = str(wb.get("source_video") or "").strip()
                src_part = f" · {esc(src_vid)}" if src_vid else ""
                wb_txt = _short_sentence(str(wb.get("transcription") or wb.get("observed_change") or ""), 75)
                depth_blocks.append(
                    f"<h4>Whiteboard ({esc(str(wb.get('topic', 'Drawing')))}{src_part} @ {wb.get('timestamp_sec', 0)}s)</h4>"
                    f"<p>{esc(wb_txt)}</p>{img_tag}"
                )

            if verbatim:
                quotes = "".join(
                    f"<li><strong>[{esc(str(seg.get('source_video', '')))} @ {seg.get('start_sec', 0)}s]</strong> {esc(seg.get('text', ''))}</li>"
                    if seg.get("source_video")
                    else f"<li><strong>[{seg.get('start_sec', 0)}s]</strong> {esc(seg.get('text', ''))}</li>"
                    for seg in verbatim
                )
                depth_blocks.append(f"<h4>Verbatim Lecturer Transcript</h4><ul>{quotes}</ul>")

            depth_html = "\n".join(depth_blocks) if depth_blocks else "<p>No extra captures recorded for this station.</p>"

            callout_blocks: list[str] = []
            for c_item in stn.get("callouts") or []:
                if not isinstance(c_item, dict):
                    continue
                c_txt = str(c_item.get("text") or "").strip()
                if not c_txt:
                    continue
                c_kind = str(c_item.get("kind") or "read_only").strip().lower()
                if c_kind == "read_only":
                    callout_blocks.append(f'<div class="callout eg"><b>Read-only input</b><div>{esc(c_txt)}</div></div>')
                else:
                    callout_blocks.append(f'<div class="callout trap"><b>Env note</b><div>{esc(c_txt)}</div></div>')

            raw_traps = [str(t).strip() for t in (stn.get("traps") or []) if str(t).strip()]
            if not raw_traps:
                raw_traps = [f"Double-check {term} parameters and outputs before moving to the next stage."]
            traps_html = "\n    ".join(
                [
                    *callout_blocks,
                    *(f'<div class="callout trap"><b>Watch out</b><div>{esc(t)}</div></div>' for t in raw_traps[:3]),
                ]
            )

            session_html = (
                f'\n  <p class="session-src"><b>Session video:</b> <code>{esc(session_videos)}</code></p>'
                if session_videos
                else ""
            )
            chapters_html.append(
                f"""<article class="chapter" id="{cid}" data-n="{l_idx}.{s_idx}" data-short="{esc(short)}" data-title="{esc(st_title)}" data-tag="{esc(tag_label)}">
  <p class="bigidea">{esc(bigidea)}</p>{session_html}
  <div class="beat"><h3 data-eb="See it first">Visual walkthrough</h3>
    <p class="lead">{esc(lead_prompt)}</p>
    <div class="viz" id="{viz_id}"></div>
  </div>
  <div class="beat"><h3 data-eb="Name it">Core concept</h3>
    <div class="nameit">
      <span class="nameit-badge">Name it</span>
      <b>{esc(term)}</b>
      <span class="nameit-d">{esc(term_desc)}</span>
    </div>
    <div class="callout eg"><b>Example</b><div>{esc(example)}</div></div>
  </div>
  <div class="beat"><h3 data-eb="Quick check">Check understanding</h3>
    <div class="mcheck" data-id="{mc_id}">
      <div class="mc-q">{esc(check['q'])}</div>
      <div class="mc-opts">
        <button type="button" data-ok="1" data-why="{esc(check['why_ok'])}">{esc(check['correct'])}</button>
        <button type="button" data-why="{esc(check['why_wrong'])}">{esc(check['wrong'])}</button>
      </div>
    </div>
  </div>
  <div class="beat"><h3 data-eb="Go deeper">Slides, GUI details &amp; verbatim notes</h3>
    <details class="depth">
      <summary><b>Complete classroom materials &amp; notes</b></summary>
      <div class="depth-body">{depth_html}</div>
    </details>
  </div>
  <div class="traps">
    {traps_html}
  </div>
</article>"""
            )

            cheat_src = f" <em>({esc(session_label)})</em>" if session_label else ""
            cheat_bullets.append(f"<li><b>{esc(st_title)}</b>{cheat_src}: {esc(term_desc)}</li>")
            flash_items.append({
                "k": f"{l_idx}.{s_idx}",
                "f": f"[{session_label}] What is {term} and why does it matter in {st_title}?" if session_label else f"What is {term} and why does it matter in {st_title}?",
                "b": f"<b>{esc(term)}</b>: {esc(term_desc)}",
            })
            distractors = [_short_sentence(d, 20) for d in siblings if d and d != term_desc][:3]
            while len(distractors) < 3:
                fallback_opts = [
                    f"Leaves {term} unconfigured and uses an arbitrary default.",
                    f"Applies only to post-processing after {st_title} completes.",
                    f"Reverses the sequence shown in {st_title}.",
                ]
                distractors.append(fallback_opts[len(distractors)])

            quiz_items.append({
                "see": cid,
                "exam": True,
                "src": tag_label,
                "q": f"In {st_title}, what does {term} do?",
                "o": [
                    [term_desc, True, f"Matches {term} as demonstrated in {st_title}."],
                    [distractors[0], False, f"That describes a different step; review {term}."],
                    [distractors[1], False, f"Not accurate for {term} in {st_title}."],
                    [distractors[2], False, f"Check the walkthrough and Name it card in {st_title}."],
                ],
                "e": f"{term}: {term_desc}",
            })

        sections_html.append(
            f"""<section class="part" data-part="{line_key}" data-title="{esc(line_name)}" data-kicker="Line {line_key}" data-eyebrow="Line {line_key} · {esc(line_name)}" data-lede="{esc(line_name)} materials from slides and lecture video.">
{"".join(chapters_html)}
</section>"""
        )

    ref = bundle.get("course_reference") if isinstance(bundle.get("course_reference"), dict) else {}
    ref_items: list[str] = []
    role_labels = {
        "read_only_provided": "Read-only input",
        "student_edit": "Student edit",
        "student_create": "Student create",
        "reference": "Reference",
    }
    for f_item in ref.get("files_and_syntax") or []:
        if not isinstance(f_item, dict) or not f_item.get("name"):
            continue
        r_lbl = role_labels.get(str(f_item.get("role") or "reference"), "Reference")
        syn = f" · <code>{esc(str(f_item['syntax_rule']))}</code>" if f_item.get("syntax_rule") else ""
        note = f" — {esc(str(f_item['note']))}" if f_item.get("note") else ""
        ref_items.append(f"<li><b>{esc(r_lbl)}:</b> <code>{esc(str(f_item['name']))}</code>{syn}{note}</li>")
    for e_item in ref.get("environments") or []:
        if not isinstance(e_item, dict) or not e_item.get("canonical_cmd"):
            continue
        vars_txt = ", ".join(
            f"<code>{esc(str(v.get('cmd', '')))}</code> ({esc(', '.join(v.get('sessions') or []))})"
            for v in (e_item.get("variants") or [])
            if isinstance(v, dict) and v.get("cmd")
        )
        var_part = f" · earlier/local: {vars_txt}" if vars_txt else ""
        note = f" — {esc(str(e_item['note']))}" if e_item.get("note") else ""
        ref_items.append(f"<li><b>Student env:</b> <code>{esc(str(e_item['canonical_cmd']))}</code>{var_part}{note}</li>")
    ref_html = (
        f'<div class="sec"><h3 data-eb="Reference">Files, syntax &amp; environments</h3><ul>{"".join(ref_items)}</ul></div>'
        if ref_items
        else ""
    )

    lines_cfg["R"] = {"name": "Review", "color": "#0b7285"}
    review_html = f"""<section class="part" data-part="R" data-title="Review" data-kicker="Review" data-eyebrow="Review · Exam prep"
  data-lede="Cheat sheet, flashcards, weak-spot queue and practice exam.">
<article class="chapter" id="r-cheat" data-n="R1" data-short="Cheat sheet" data-title="Cheat sheet" data-count="no">
  <p class="bigidea">Key concepts extracted from all slides and recordings.</p>
  {ref_html}<div class="sec"><h3 data-eb="Summary">Course overview</h3><ul>{"".join(cheat_bullets)}</ul></div>
</article>
<article class="chapter" id="r-cards" data-n="R2" data-short="Flashcards" data-title="Flashcards" data-count="no">
  <p class="bigidea">Tap the card to flip it. Mark Still shaky or Got it to tune your review.</p>
  <div class="flash"></div>
  <div class="sec"><h3 data-eb="Weak-spot queue">Needs another look</h3><div class="weak-queue"></div></div>
</article>
<article class="chapter" id="r-exam" data-n="R3" data-short="Practice exam" data-title="Practice exam" data-count="no">
  <p class="bigidea">Mixed questions linked back to their source stations.</p>
  <div class="quiz" data-set="exam"></div>
</article>
</section>
<p class="foot">Generated by course-colab-pipeline for Metro Engine v2.0. Progress stays local in this browser.</p>"""

    guide_meta = {
        "id": guide_id,
        "v2": True,
        "title": title,
        "highlight": title.split()[-1] if len(title.split()) > 1 else "",
        "icon": title.split()[0][:4],
        "eyebrow": f"{title} · Slides + Lecture Recordings",
        "lede": "Interactive study guide with grounded GUI walkthroughs, whiteboard overlays, and verbatim notes.",
        "subtitle": title,
        "description": f"Offline study guide for {title}",
        "terminus": "Exam Ready",
        "lang": "en",
        "lines": lines_cfg,
    }

    (dest / "guide.json").write_text(json.dumps(guide_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (dest / "content.html").write_text("\n".join(sections_html) + "\n" + review_html + "\n", encoding="utf-8")
    (dest / "quiz.json").write_text(json.dumps(quiz_items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (dest / "flash.json").write_text(json.dumps(flash_items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (dest / "visuals.js").write_text("\n".join(visuals_js_parts) + "\n", encoding="utf-8")
    (dest / "style.css").write_text("/* Course-specific overrides (optional) */\n", encoding="utf-8")
    return dest
