"""Export extracted Course Knowledge Bundle into a valid Metro Engine v2.0 guide folder."""
from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path
from typing import Any

LINE_PALETTE = ["#1b79cd", "#cf450e", "#29823b", "#7048e8", "#a61e4d", "#b35c00"]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "course-guide"


def _copy_asset(src_path: str | None, assets_dir: Path, prefix: str, index: int) -> str | None:
    if not src_path:
        return None
    src = Path(src_path)
    if not src.is_file():
        return None
    assets_dir.mkdir(parents=True, exist_ok=True)
    dest_name = f"{prefix}-{index:03d}{src.suffix.lower() or '.png'}"
    shutil.copy2(src, assets_dir / dest_name)
    return f"assets/{dest_name}"


def _short_sentence(text: str, max_words: int = 28) -> str:
    words = text.strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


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
                "example": "Review the captured slides and GUI steps below.",
                "slides": bundle.get("slides", []),
                "gui_steps": bundle.get("gui_steps", []),
                "whiteboards": bundle.get("whiteboards", []),
                "verbatim": bundle.get("transcript_segments", []),
            }],
        }]

    lines_cfg: dict[str, dict[str, str]] = {}
    sections_html: list[str] = []
    visuals_js_parts: list[str] = []
    quiz_items: list[dict[str, Any]] = []
    flash_items: list[dict[str, str]] = []
    cheat_bullets: list[str] = []
    asset_counter = 1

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
            short = stn.get("short", f"Topic {s_idx}")
            st_title = stn.get("title", short)
            bigidea = _short_sentence(stn.get("bigidea") or f"Understand {st_title} step by step.", 26)
            term = stn.get("term") or st_title
            term_desc = _short_sentence(stn.get("term_desc") or f"Core concept from {line_name}.", 26)
            example = _short_sentence(stn.get("example") or "Follow the recorded classroom walkthrough below.", 24)

            # Build interactive step visual for this station
            gui_steps = stn.get("gui_steps", [])
            whiteboards = stn.get("whiteboards", [])
            slides = stn.get("slides", [])
            verbatim = stn.get("verbatim", [])

            step_nodes = [{"t": "Slides", "sub": f"{len(slides)} slide(s)"},
                          {"t": "GUI / Board", "sub": f"{len(gui_steps) + len(whiteboards)} capture(s)"},
                          {"t": "Verbatim", "sub": f"{len(verbatim)} quote(s)"}]
            viz_spec = {
                "alt": f"Learning flow for {st_title}",
                "nodes": step_nodes,
                "steps": [
                    {"t": "1. Slide overview", "d": f"Start from the deck concepts in {st_title}.", "on": [0]},
                    {
                        "t": "2. Watch GUI & board actions",
                        "d": "Inspect exact clicks and whiteboard drawings captured from class.",
                        "on": [1],
                        "predict": {
                            "q": f"After viewing the slides for {short}, where do exact button clicks and drawings live?",
                            "o": [
                                ["In the Exam Depth captures below", True, "Every GUI frame and whiteboard sketch is stored inside Exam Depth."],
                                ["They are discarded", False, "The pipeline preserves every GUI action and whiteboard capture."],
                            ],
                        },
                    },
                    {"t": "3. Verify with verbatim quotes", "d": "Cross-check exact lecturer phrasing.", "on": [2]},
                ],
            }
            visuals_js_parts.append(f'Kit.flow({json.dumps(viz_id)}, {json.dumps(viz_spec, ensure_ascii=False)});')

            depth_blocks: list[str] = []
            for sl in slides:
                rel_img = _copy_asset(sl.get("image_path"), assets_dir, "slide", asset_counter)
                if rel_img:
                    asset_counter += 1
                img_tag = f'<p><img src="{esc(rel_img)}" alt="Slide {sl.get("slide_number", 1)}" style="max-width:100%"></p>' if rel_img else ""
                lines_txt = "<br>".join(esc(x) for x in sl.get("body_lines", []))
                notes_txt = f"<p><em>Speaker notes:</em> {esc(sl['speaker_notes'])}</p>" if sl.get("speaker_notes") else ""
                depth_blocks.append(
                    f"<h4>Slide {int(sl.get('slide_number', 1))}: {esc(sl.get('title', ''))}</h4>"
                    f"<p>{lines_txt}</p>{notes_txt}{img_tag}"
                )

            for gui in gui_steps:
                rel_img = _copy_asset(gui.get("image_path"), assets_dir, "gui", asset_counter)
                if rel_img:
                    asset_counter += 1
                img_tag = f'<p><img src="{esc(rel_img)}" alt="GUI at {gui.get("timestamp_sec", 0)}s" style="max-width:100%"></p>' if rel_img else ""
                depth_blocks.append(
                    f"<h4>GUI Walkthrough ({esc(str(gui.get('app_name', 'App')))} @ {gui.get('timestamp_sec', 0)}s)</h4>"
                    f"<p>{esc(gui.get('instructions', ''))}</p>{img_tag}"
                )

            for wb in whiteboards:
                rel_img = _copy_asset(wb.get("image_path"), assets_dir, "board", asset_counter)
                if rel_img:
                    asset_counter += 1
                img_tag = f'<p><img src="{esc(rel_img)}" alt="Whiteboard at {wb.get("timestamp_sec", 0)}s" style="max-width:100%"></p>' if rel_img else ""
                depth_blocks.append(
                    f"<h4>Whiteboard ({esc(str(wb.get('topic', 'Drawing')))} @ {wb.get('timestamp_sec', 0)}s)</h4>"
                    f"<p>{esc(wb.get('transcription', ''))}</p>{img_tag}"
                )

            if verbatim:
                quotes = "".join(
                    f"<li><strong>[{seg.get('start_sec', 0)}s]</strong> {esc(seg.get('text', ''))}</li>"
                    for seg in verbatim
                )
                depth_blocks.append(f"<h4>Verbatim Lecturer Transcript</h4><ul>{quotes}</ul>")

            depth_html = "\n".join(depth_blocks) if depth_blocks else "<p>No extra captures recorded for this station.</p>"

            chapters_html.append(
                f"""<article class="chapter" id="{cid}" data-n="{l_idx}.{s_idx}" data-short="{esc(short)}" data-title="{esc(st_title)}" data-tag="{esc(line_name)}">
  <p class="bigidea">{esc(bigidea)}</p>
  <div class="beat"><h3 data-eb="See it first">Visual workflow</h3>
    <p class="lead">Step through how slides, GUI demos, and verbatim notes connect here.</p>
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
      <div class="mc-q">Which source in this station holds the exact lecturer phrasing and button sequence?</div>
      <div class="mc-opts">
        <button type="button" data-ok="1" data-why="Correct! Exam Depth stores every slide, GUI click sequence, whiteboard capture, and verbatim quote.">Exam Depth captures below</button>
        <button type="button" data-why="Not quite — Plain Intuition summarizes the big idea first, while Exam Depth holds full verbatim &amp; GUI details.">Plain Intuition header only</button>
      </div>
    </div>
  </div>
  <div class="beat"><h3 data-eb="Go deeper">Slides, GUI steps, whiteboard &amp; verbatim notes</h3>
    <details class="depth">
      <summary><b>Complete classroom materials &amp; captures</b></summary>
      <div class="depth-body">{depth_html}</div>
    </details>
  </div>
  <div class="traps">
    <div class="callout trap"><b>Watch GUI state order</b><div>Verify every menu step and whiteboard constraint inside Exam Depth before skipping ahead.</div></div>
  </div>
</article>"""
            )

            cheat_bullets.append(f"<li><b>{esc(st_title)}</b>: {esc(term_desc)}</li>")
            flash_items.append({
                "k": f"{l_idx}.{s_idx}",
                "f": f"What are the key takeaways for {st_title}?",
                "b": f"<b>{esc(term)}</b>: {esc(term_desc)}",
            })
            quiz_items.append({
                "see": cid,
                "exam": True,
                "src": line_name,
                "q": f"In {st_title}, what does {term} refer to?",
                "o": [
                    [term_desc, True, "Matches the concept taught in slides and lecture."],
                    ["An unrelated topic outside this module", False, "Review the Name it card in this station."],
                    ["A skipped slide omitted from the guide", False, "Every slide and lecture capture is preserved."],
                    ["Only decorative UI chrome", False, "Focus on the conceptual definition and GUI steps."],
                ],
                "e": f"{term}: {term_desc}",
            })

        sections_html.append(
            f"""<section class="part" data-part="{line_key}" data-title="{esc(line_name)}" data-kicker="Line {line_key}" data-eyebrow="Line {line_key} · {esc(line_name)}" data-lede="{esc(line_name)} materials from slides and lecture video.">
{"".join(chapters_html)}
</section>"""
        )

    lines_cfg["R"] = {"name": "Review", "color": "#0b7285"}
    review_html = f"""<section class="part" data-part="R" data-title="Review" data-kicker="Review" data-eyebrow="Review · Exam prep"
  data-lede="Cheat sheet, flashcards, weak-spot queue and practice exam.">
<article class="chapter" id="r-cheat" data-n="R1" data-short="Cheat sheet" data-title="Cheat sheet" data-count="no">
  <p class="bigidea">Key concepts extracted from all slides and recordings.</p>
  <div class="sec"><h3 data-eb="Summary">Course overview</h3><ul>{"".join(cheat_bullets)}</ul></div>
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
        "lede": "Interactive study guide compiled from Google Drive PPTX decks and Zoom recordings.",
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
