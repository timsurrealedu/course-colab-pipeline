"""Transcript-first Pass 0 (course context) and Pass 2 (cross-session synthesis) with pluggable backends."""
from __future__ import annotations

import copy
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from course_pipeline.bundle_builder import build_transcript_window, normalize_check

GEMINI_BASE = "https://generativelanguage.googleapis.com"
VALID_MODES = {"student_workflow", "file_inspection", "concept_explanation", "presenter_setup", "troubleshooting"}
VALID_FILE_ROLES = {"read_only_provided", "student_edit", "student_create", "reference"}
LocalRunner = Callable[[str, int], str]


def _empty_context() -> dict[str, Any]:
    return {"environments": [], "files_and_syntax": [], "videos": {}}


def resolve_backend(
    backend: str = "auto",
    api_key: str | None = None,
    local_runner: LocalRunner | None = None,
) -> str:
    """Resolve synthesis backend to one of: 'gemini', 'local_qwen', or 'none'."""
    b = (backend or "auto").strip().lower()
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if b == "none":
        return "none"
    if b == "gemini":
        return "gemini" if key else "none"
    if b == "local_qwen":
        return "local_qwen" if local_runner is not None else "none"
    if key:
        return "gemini"
    if local_runner is not None:
        return "local_qwen"
    return "none"


def _extract_json_obj(raw_text: str) -> dict[str, Any] | None:
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    candidate = fenced.group(1) if fenced else cleaned
    if not candidate.startswith("{"):
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _gemini_generate_json(prompt: str, key: str, model: str = "gemini-2.5-flash", timeout: int = 180) -> dict[str, Any]:
    url = f"{GEMINI_BASE}/v1beta/models/{model}:generateContent?key={key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1, "maxOutputTokens": 16384},
    }
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    for attempt in range(3):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw = body["candidates"][0]["content"]["parts"][0]["text"]
            parsed = _extract_json_obj(raw)
            if parsed is None:
                raise ValueError("Gemini returned non-JSON synthesis payload.")
            return parsed
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 500, 503) and attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini HTTP {exc.code}: {err_body[:300]}") from exc
    raise RuntimeError("Gemini synthesis request failed after retries")


def _run_json_prompt(
    prompt: str,
    *,
    resolved_backend: str,
    model: str,
    api_key: str | None,
    local_runner: LocalRunner | None,
    max_new_tokens: int = 2048,
) -> dict[str, Any]:
    if resolved_backend == "gemini":
        key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        return _gemini_generate_json(prompt, key, model=model)
    if resolved_backend == "local_qwen" and local_runner is not None:
        raw = local_runner(prompt, max_new_tokens)
        parsed = _extract_json_obj(raw)
        if parsed is None:
            raise ValueError("local_qwen returned non-JSON synthesis payload.")
        return parsed
    return {}


def _compact_transcripts(transcript_segments: list[dict[str, Any]], block_sec: float = 60.0) -> dict[str, list[dict[str, Any]]]:
    by_video: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for seg in transcript_segments:
        vid = str(seg.get("source_video") or "").strip()
        txt = str(seg.get("text") or "").strip()
        if not vid or not txt:
            continue
        t = float(seg.get("start_sec") or 0.0)
        b_idx = max(0, int(t // block_sec))
        by_video[vid][b_idx].append(txt)

    out: dict[str, list[dict[str, Any]]] = {}
    for vid, buckets in by_video.items():
        out[vid] = [
            {
                "t0": int(b_idx * block_sec),
                "t1": int((b_idx + 1) * block_sec),
                "txt": " ".join(txts)[:700],
            }
            for b_idx, txts in sorted(buckets.items())
        ]
    return out


def _normalize_course_context(raw: dict[str, Any]) -> dict[str, Any]:
    envs: list[dict[str, Any]] = []
    for e in raw.get("environments") or []:
        if not isinstance(e, dict) or not str(e.get("canonical_cmd") or "").strip():
            continue
        variants = [
            {
                "cmd": str(v.get("cmd") or "").strip(),
                "sessions": [str(s) for s in (v.get("sessions") or []) if str(s).strip()],
                "scope": str(v.get("scope") or "presenter_local").strip(),
            }
            for v in (e.get("variants") or [])
            if isinstance(v, dict) and str(v.get("cmd") or "").strip()
        ]
        envs.append({
            "canonical_cmd": str(e["canonical_cmd"]).strip(),
            "variants": variants,
            "note": str(e.get("note") or "").strip(),
        })

    files: list[dict[str, Any]] = []
    for f in raw.get("files_and_syntax") or []:
        if not isinstance(f, dict) or not str(f.get("name") or "").strip():
            continue
        role = str(f.get("role") or "reference").strip()
        if role not in VALID_FILE_ROLES:
            role = "reference"
        files.append({
            "name": str(f["name"]).strip(),
            "role": role,
            "syntax_rule": str(f.get("syntax_rule") or "").strip(),
            "note": str(f.get("note") or "").strip(),
        })

    videos: dict[str, dict[str, Any]] = {}
    raw_videos = raw.get("videos")
    if isinstance(raw_videos, dict):
        for v_name, v_obj in raw_videos.items():
            if not isinstance(v_obj, dict):
                continue
            chapters: list[dict[str, Any]] = []
            for ch in v_obj.get("chapters") or []:
                if not isinstance(ch, dict):
                    continue
                mode = str(ch.get("mode") or "concept_explanation").strip()
                if mode not in VALID_MODES:
                    mode = "concept_explanation"
                s0 = float(ch.get("start_sec") or 0.0)
                s1 = float(ch.get("end_sec") or s0)
                chapters.append({
                    "start_sec": min(s0, s1),
                    "end_sec": max(s0, s1),
                    "title": str(ch.get("title") or "").strip()[:90],
                    "mode": mode,
                    "brief": str(ch.get("brief") or "").strip()[:240],
                    "skip_vlm": bool(ch.get("skip_vlm", False)),
                })
            if chapters:
                videos[str(v_name)] = {"chapters": chapters}

    return {"environments": envs, "files_and_syntax": files, "videos": videos}


def build_course_context(
    transcript_segments: list[dict[str, Any]],
    slides: list[dict[str, Any]] | None = None,
    *,
    backend: str = "auto",
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
    local_runner: LocalRunner | None = None,
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Pass 0: analyze full transcripts + slide titles before VLM runs to build course_context.json."""
    c_path = Path(cache_path) if cache_path else None
    if c_path and c_path.is_file():
        try:
            cached = json.loads(c_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                return _normalize_course_context(cached)
        except (OSError, json.JSONDecodeError):
            pass

    resolved = resolve_backend(backend=backend, api_key=api_key, local_runner=local_runner)
    if resolved == "none" or not transcript_segments:
        return _empty_context()

    prompt_header = (
        "Analyze these full course lecture transcripts and slide titles across all sessions. "
        "Return minified JSON only with keys: environments, files_and_syntax, videos.\n"
        "Schema:\n"
        '{"environments":[{"canonical_cmd":"<student env/cmd>","variants":[{"cmd":"<local cmd>","sessions":["<video>"],"scope":"presenter_local"}],"note":"<why>"}],'
        '"files_and_syntax":[{"name":"<filename>","role":"read_only_provided|student_edit|student_create|reference","syntax_rule":"<syntax>","note":"<guidance>"}],'
        '"videos":{"<video_name>":{"chapters":[{"start_sec":0,"end_sec":300,"title":"<topic>","mode":"student_workflow|file_inspection|concept_explanation|presenter_setup|troubleshooting","brief":"<1 sentence>","skip_vlm":false}]}}}\n'
        "Rules: Mark pre-made lecturer files as read_only_provided. Set skip_vlm=true only for Zoom waiting/attendance or off-topic personal setup.\n"
    )

    try:
        compacted_videos = _compact_transcripts(transcript_segments)
        slide_titles = [
            {"file": s.get("source_file"), "title": s.get("title")}
            for s in (slides or [])[:60]
            if isinstance(s, dict) and s.get("title")
        ]
        if resolved == "local_qwen" and len(compacted_videos) > 1:
            merged_videos: dict[str, Any] = {}
            raw_envs: list[dict[str, Any]] = []
            raw_files: list[dict[str, Any]] = []
            for v_name, blocks in compacted_videos.items():
                v_payload = {"slides": slide_titles[:20], "videos": {v_name: blocks}}
                v_raw = _run_json_prompt(
                    prompt_header + f"INPUT:{json.dumps(v_payload, ensure_ascii=False, separators=(',', ':'))}",
                    resolved_backend=resolved,
                    model=model,
                    api_key=api_key,
                    local_runner=local_runner,
                    max_new_tokens=1536,
                )
                if isinstance(v_raw.get("videos"), dict):
                    merged_videos.update(v_raw["videos"])
                for e in v_raw.get("environments") or []:
                    if isinstance(e, dict):
                        raw_envs.append({"session": v_name, **e})
                for f in v_raw.get("files_and_syntax") or []:
                    if isinstance(f, dict):
                        raw_files.append({"session": v_name, **f})

            if raw_envs or raw_files:
                merge_prompt = (
                    "Reconcile environments and files_and_syntax across all course sessions. "
                    "Merge duplicates and distinguish canonical student commands from presenter_local variants. "
                    "Return minified JSON only with keys: environments, files_and_syntax.\n"
                    f"INPUT:{json.dumps({'environments': raw_envs, 'files_and_syntax': raw_files}, ensure_ascii=False, separators=(',', ':'))}"
                )
                merged_meta = _run_json_prompt(
                    merge_prompt,
                    resolved_backend=resolved,
                    model=model,
                    api_key=api_key,
                    local_runner=local_runner,
                    max_new_tokens=1536,
                )
                raw = {
                    "environments": merged_meta.get("environments") or raw_envs,
                    "files_and_syntax": merged_meta.get("files_and_syntax") or raw_files,
                    "videos": merged_videos,
                }
            else:
                raw = {"environments": [], "files_and_syntax": [], "videos": merged_videos}
        else:
            compact_payload = {"slides": slide_titles, "videos": compacted_videos}
            raw = _run_json_prompt(
                prompt_header + f"INPUT:{json.dumps(compact_payload, ensure_ascii=False, separators=(',', ':'))}",
                resolved_backend=resolved,
                model=model,
                api_key=api_key,
                local_runner=local_runner,
                max_new_tokens=2048,
            )
        ctx = _normalize_course_context(raw)
        if c_path:
            c_path.parent.mkdir(parents=True, exist_ok=True)
            c_path.write_text(json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")
        return ctx
    except Exception as exc:
        print(f"[synthesizer] Pass 0 skipped ({exc}); continuing with empty context.", flush=True)
        return _empty_context()


def synthesize_bundle(
    bundle: dict[str, Any],
    course_context: dict[str, Any] | None = None,
    *,
    backend: str = "auto",
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
    local_runner: LocalRunner | None = None,
) -> dict[str, Any]:
    """Pass 2: refine station pedagogy & reconcile cross-session discrepancies without mutating VLM coordinates."""
    if isinstance(course_context, dict) and not bundle.get("course_reference"):
        envs = course_context.get("environments") or []
        files = course_context.get("files_and_syntax") or []
        if envs or files:
            bundle["course_reference"] = {"environments": envs, "files_and_syntax": files}

    resolved = resolve_backend(backend=backend, api_key=api_key, local_runner=local_runner)
    if resolved == "none":
        return bundle

    station_map: dict[str, dict[str, Any]] = {}
    event_map: dict[str, dict[str, Any]] = {}
    req_stations: dict[str, Any] = {}

    for m_idx, mod in enumerate(bundle.get("modules") or []):
        for s_idx, stn in enumerate(mod.get("stations") or []):
            if not (stn.get("gui_steps") or stn.get("whiteboards") or stn.get("verbatim")):
                continue
            sid = f"m{m_idx}_s{s_idx}"
            station_map[sid] = stn

            stn_verbs = stn.get("verbatim") or []
            stn_vid = str(stn.get("source_video") or "")
            all_ev_items: list[tuple[str, dict[str, Any]]] = []
            for i, g in enumerate(stn.get("gui_steps") or []):
                ev_id = f"{sid}_g{i}"
                event_map[ev_id] = g
                spoken = build_transcript_window(
                    stn_verbs,
                    stn_vid,
                    float(g.get("timestamp_sec") or 0.0),
                    before_sec=25.0,
                    after_sec=35.0,
                    before_chars=300,
                    after_chars=450,
                )
                all_ev_items.append((
                    ev_id,
                    {
                        "t": g.get("timestamp_sec"),
                        "kind": g.get("kind") or "GUI_DEMO",
                        "app": g.get("app_name") or "",
                        "obs": str(g.get("observed_change") or g.get("instructions") or "")[:160],
                        "spoken": spoken,
                        "cmd": str(g.get("cmd") or "")[:100],
                        "local": bool(g.get("is_presenter_local", False)),
                        "mark_labels": [str(m.get("label") or "") for m in (g.get("marks") or [])],
                    },
                ))
            for i, w in enumerate(stn.get("whiteboards") or []):
                ev_id = f"{sid}_w{i}"
                event_map[ev_id] = w
                spoken = build_transcript_window(
                    stn_verbs,
                    stn_vid,
                    float(w.get("timestamp_sec") or 0.0),
                    before_sec=25.0,
                    after_sec=35.0,
                    before_chars=300,
                    after_chars=450,
                )
                all_ev_items.append((
                    ev_id,
                    {
                        "t": w.get("timestamp_sec"),
                        "kind": w.get("kind") or "WHITEBOARD",
                        "topic": w.get("topic") or "",
                        "obs": str(w.get("observed_change") or w.get("transcription") or "")[:160],
                        "spoken": spoken,
                        "mark_labels": [str(m.get("label") or "") for m in (w.get("marks") or [])],
                    },
                ))
            if len(all_ev_items) > 12:
                # Cap Pass 2 payload to 12 representative events so local_qwen never overflows max_new_tokens
                step_idx = [round(k * (len(all_ev_items) - 1) / 11) for k in range(12)]
                all_ev_items = [all_ev_items[idx] for idx in sorted(set(step_idx))]
            ev_req = dict(all_ev_items)

            transcript_excerpt = " ".join(
                str(seg.get("text") or "").strip() for seg in (stn.get("verbatim") or [])[:25]
            )[:1800]
            req_stations[sid] = {
                "video": stn.get("source_video") or "",
                "mode": stn.get("mode") or "",
                "title": stn.get("title") or "",
                "transcript": transcript_excerpt,
                "events": ev_req,
            }

    if not req_stations:
        return bundle

    synth_prompt_header = (
        "Synthesize accurate Metro study-guide stations from these lecture chapters, transcripts, and VLM observations. "
        "Return minified JSON only with optional 'course_reference' and 'stations' keyed by exact station IDs.\n"
        "Per station keys: short (<=18 chars), title, bigidea (<=26 words), term, term_desc (<=26 words), example, "
        "traps (list of strings), check ({q,correct,wrong,why_ok,why_wrong}), "
        "callouts ([{kind:'read_only'|'env_note',text:'...'}]), "
        "events ({<ev_id>:{action_title,summary,details,cmd,mark_labels:[...]}}).\n"
        "Rules: Ground every step's details and station bigidea/term_desc/traps directly in each event's 'spoken' transcript (translate Indonesian/mixed speech into clear English, keeping exact equations, parameter values, and caveats; never assume what is not spoken or shown). "
        "Never tell students to create/edit read_only_provided files—frame inspection steps as 'Inspect...' or 'Note syntax...'. "
        "Flag presenter-local commands/paths and state canonical student commands. Keep mark_labels same length as input.\n"
    )

    if resolved == "local_qwen" or len(req_stations) > 6:
        batches: list[dict[str, Any]] = []
        for m_idx, mod in enumerate(bundle.get("modules") or []):
            mod_sids = {
                f"m{m_idx}_s{s_idx}": req_stations[f"m{m_idx}_s{s_idx}"]
                for s_idx in range(len(mod.get("stations") or []))
                if f"m{m_idx}_s{s_idx}" in req_stations
            }
            if mod_sids:
                batches.append(mod_sids)
    else:
        batches = [req_stations]

    merged_raw: dict[str, Any] = {"stations": {}}
    any_ok = False
    for batch_stations in batches:
        req_payload = {
            "course_reference": bundle.get("course_reference") or {"environments": [], "files_and_syntax": []},
            "stations": batch_stations,
        }
        prompt = synth_prompt_header + f"INPUT:{json.dumps(req_payload, ensure_ascii=False, separators=(',', ':'))}"
        try:
            b_raw = _run_json_prompt(
                prompt,
                resolved_backend=resolved,
                model=model,
                api_key=api_key,
                local_runner=local_runner,
                max_new_tokens=2560,
            )
            any_ok = True
            if isinstance(b_raw.get("course_reference"), dict):
                merged_raw["course_reference"] = b_raw["course_reference"]
            if isinstance(b_raw.get("stations"), dict):
                merged_raw["stations"].update(b_raw["stations"])
        except Exception as exc:
            print(f"[synthesizer] Pass 2 batch skipped ({exc}).", flush=True)

    if not any_ok:
        return bundle
    raw = merged_raw

    updated = copy.deepcopy(bundle)
    # Rebuild maps against deep-copied bundle
    u_stations: dict[str, dict[str, Any]] = {}
    u_events: dict[str, dict[str, Any]] = {}
    for m_idx, mod in enumerate(updated.get("modules") or []):
        for s_idx, stn in enumerate(mod.get("stations") or []):
            sid = f"m{m_idx}_s{s_idx}"
            u_stations[sid] = stn
            for i, g in enumerate(stn.get("gui_steps") or []):
                u_events[f"{sid}_g{i}"] = g
            for i, w in enumerate(stn.get("whiteboards") or []):
                u_events[f"{sid}_w{i}"] = w

    if isinstance(raw.get("course_reference"), dict):
        ref = raw["course_reference"]
        if ref.get("environments") or ref.get("files_and_syntax"):
            updated["course_reference"] = {
                "environments": ref.get("environments") or [],
                "files_and_syntax": ref.get("files_and_syntax") or [],
            }

    raw_stations = raw.get("stations")
    if isinstance(raw_stations, dict):
        for sid, patch in raw_stations.items():
            stn = u_stations.get(sid)
            if not stn or not isinstance(patch, dict):
                continue
            for key in ("short", "title", "bigidea", "term", "term_desc", "example"):
                val = str(patch.get(key) or "").strip()
                if val:
                    stn[key] = val[:18] if key == "short" else (val[:90] if key == "title" else val)
            if isinstance(patch.get("traps"), list):
                cleaned_traps = [str(t).strip() for t in patch["traps"] if str(t).strip()]
                if cleaned_traps:
                    stn["traps"] = cleaned_traps
            norm_chk = normalize_check(patch.get("check"))
            if norm_chk:
                stn["check"] = norm_chk
            if isinstance(patch.get("callouts"), list):
                callouts = [
                    {"kind": str(c.get("kind") or "read_only").strip(), "text": str(c.get("text") or "").strip()}
                    for c in patch["callouts"]
                    if isinstance(c, dict) and str(c.get("text") or "").strip()
                ]
                if callouts:
                    stn["callouts"] = callouts

            ev_patches = patch.get("events")
            if isinstance(ev_patches, dict):
                for ev_id, ev_patch in ev_patches.items():
                    ev = u_events.get(ev_id)
                    if not ev or not isinstance(ev_patch, dict):
                        continue
                    if str(ev_patch.get("action_title") or "").strip():
                        ev["action_title"] = str(ev_patch["action_title"]).strip()
                    if str(ev_patch.get("summary") or "").strip():
                        ev["summary"] = str(ev_patch["summary"]).strip()
                    if str(ev_patch.get("details") or "").strip():
                        txt = str(ev_patch["details"]).strip()
                        if "instructions" in ev:
                            ev["instructions"] = txt
                        if "transcription" in ev:
                            ev["transcription"] = txt
                    if "cmd" in ev_patch and ev_patch["cmd"] is not None and "cmd" in ev:
                        ev["cmd"] = str(ev_patch["cmd"]).strip()
                    new_labels = ev_patch.get("mark_labels")
                    marks = ev.get("marks")
                    if resolved != "local_qwen" and isinstance(new_labels, list) and isinstance(marks, list):
                        for m_obj, lbl in zip(marks, new_labels):
                            if isinstance(m_obj, dict) and str(lbl or "").strip():
                                m_obj["label"] = str(lbl).strip()[:64]
    return updated
