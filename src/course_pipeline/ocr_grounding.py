"""Deterministic OCR mark-snapping and frame-consistency verification (optional RapidOCR)."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

EDGE_MIN = 12.0
EDGE_MAX = 988.0

_STOP_WORDS = {
    "click", "clicked", "select", "selected", "button", "field", "input", "menu", "option",
    "icon", "box", "dropdown", "window", "folder", "to", "on", "the", "a", "an", "for",
    "in", "of", "with", "now", "contains", "set", "from", "launch", "typed", "command",
    "value", "area", "bar", "section", "allow", "changes",
}
_OCR_ENGINE: Any = None
_OCR_UNAVAILABLE = False
_OCR_CACHE: dict[str, list[dict[str, Any]]] = {}


def _get_ocr_engine() -> Any:
    global _OCR_ENGINE, _OCR_UNAVAILABLE
    if _OCR_UNAVAILABLE:
        return None
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
            _OCR_ENGINE = RapidOCR()
        except Exception:
            _OCR_UNAVAILABLE = True
            return None
    return _OCR_ENGINE


def extract_ocr_lines(img_path: str | None) -> list[dict[str, Any]] | None:
    """Run RapidOCR on img_path and return 0..1000 normalized text lines, or None if unavailable."""
    if not img_path or not Path(img_path).is_file():
        return None
    key = str(Path(img_path).resolve())
    if key in _OCR_CACHE:
        return _OCR_CACHE[key]
    engine = _get_ocr_engine()
    if engine is None:
        return None

    try:
        from PIL import Image

        with Image.open(img_path) as im:
            w, h = im.size
        if w <= 0 or h <= 0:
            return None
        res, _ = engine(img_path)
        lines: list[dict[str, Any]] = []
        for item in res or []:
            if not item or len(item) < 2:
                continue
            pts, txt = item[0], str(item[1] or "").strip()
            if not txt or not pts:
                continue
            xs = [float(p[0]) * 1000.0 / w for p in pts]
            ys = [float(p[1]) * 1000.0 / h for p in pts]
            x0, x1 = max(0.0, min(xs)), min(1000.0, max(xs))
            y0, y1 = max(0.0, min(ys)), min(1000.0, max(ys))
            lines.append({
                "text": txt,
                "x": round(x0, 1),
                "y": round(y0, 1),
                "w": round(max(1.0, x1 - x0), 1),
                "h": round(max(1.0, y1 - y0), 1),
                "cx": round((x0 + x1) / 2.0, 1),
                "cy": round((y0 + y1) / 2.0, 1),
            })
        _OCR_CACHE[key] = lines
        return lines
    except Exception:
        return None


def _tokens(text: str, *, prefer_quoted: bool = False) -> list[str]:
    source = text
    if prefer_quoted:
        quoted = re.findall(r"'([^']{1,40})'", text)
        if quoted:
            q_toks = _tokens(" ".join(quoted), prefer_quoted=False)
            if q_toks:
                return q_toks
    raw = re.findall(r"[a-z0-9_.\-]+", source.lower())
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        t = tok.strip("._-")
        if t and t not in _STOP_WORDS and (len(t) >= 2 or t.isdigit()) and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _match_score(target_toks: list[str], ocr_text: str, *, reject_long: bool = False) -> tuple[float, float, float, bool]:
    """Return (f1, recall, precision, exact_specific) against ocr_text."""
    if not target_toks or not ocr_text:
        return 0.0, 0.0, 0.0, False
    low = ocr_text.lower()
    ocr_words_list = re.findall(r"[a-z0-9_.\-]+", low)
    if reject_long and len(ocr_words_list) > max(6, len(target_toks) + 3):
        return 0.0, 0.0, 0.0, False
    ocr_words = set(ocr_words_list)
    hits = 0
    exact_specific = False
    for tok in target_toks:
        if tok in ocr_words or (len(tok) >= 3 and tok in low):
            hits += 1
            if any(c.isdigit() or c in "._" for c in tok):
                exact_specific = True
    if hits == 0:
        return 0.0, 0.0, 0.0, False
    recall = hits / len(target_toks)
    precision = hits / max(1, len(ocr_words))
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return f1, recall, precision, exact_specific


def _mark_bounds(m: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
    k = m.get("kind")
    if k in ("box", "type", "highlight"):
        x, y, w, h = float(m["x"]), float(m["y"]), float(m["w"]), float(m["h"])
        return x, y, x + w, y + h, x + w / 2.0, y + h / 2.0
    cx, cy = float(m["x"]), float(m["y"])
    r = float(m.get("r", 30.0)) if k == "circle" else 30.0
    return cx - r, cy - r, cx + r, cy + r, cx, cy


def _is_chrome(line: dict[str, Any]) -> bool:
    cx, cy = float(line["cx"]), float(line["cy"])
    return (cx >= 830.0 and cy <= 165.0) or (cx <= 220.0 and cy <= 55.0)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _snap_mark_to_line(
    m: dict[str, Any],
    line: dict[str, Any],
    all_lines: list[dict[str, Any]],
    want_input_box: bool,
) -> dict[str, Any]:
    out = dict(m)
    target_line = line
    if want_input_box and line["text"].strip().endswith(":"):
        lx1 = float(line["x"]) + float(line["w"])
        lcy = float(line["cy"])
        right_cands = [
            c
            for c in all_lines
            if c is not line
            and not _is_chrome(c)
            and len(c["text"]) <= 24
            and abs(float(c["cy"]) - lcy) <= 24.0
            and 0.0 <= float(c["x"]) - lx1 <= 220.0
        ]
        if right_cands:
            target_line = min(right_cands, key=lambda c: float(c["x"]) - lx1)
        else:
            nx = _clamp(lx1 + 18.0, EDGE_MIN, EDGE_MAX - 80.0)
            ny = _clamp(float(line["y"]) - 6.0, EDGE_MIN, EDGE_MAX - 34.0)
            nw = min(110.0, EDGE_MAX - nx)
            nh = min(max(34.0, float(line["h"]) + 12.0), EDGE_MAX - ny)
            if out["kind"] in ("box", "type", "highlight"):
                out["x"], out["y"], out["w"], out["h"] = round(nx, 1), round(ny, 1), round(nw, 1), round(nh, 1)
            elif out["kind"] == "click":
                out["x"], out["y"] = round(nx + nw / 2.0, 1), round(ny + nh / 2.0, 1)
            elif out["kind"] == "circle":
                r = float(out.get("r", 24.0))
                out["x"] = round(_clamp(nx + nw / 2.0, EDGE_MIN + r, EDGE_MAX - r), 1)
                out["y"] = round(_clamp(ny + nh / 2.0, EDGE_MIN + r, EDGE_MAX - r), 1)
            return out

    ox, oy, ow, oh = float(target_line["x"]), float(target_line["y"]), float(target_line["w"]), float(target_line["h"])
    ocx, ocy = float(target_line["cx"]), float(target_line["cy"])
    k = out.get("kind")
    if k == "click":
        out["x"] = round(_clamp(ocx, EDGE_MIN, EDGE_MAX), 1)
        out["y"] = round(_clamp(ocy, EDGE_MIN, EDGE_MAX), 1)
    elif k == "circle":
        r = _clamp(max(ow, oh) / 2.0 + 6.0, 16.0, 36.0)
        out["r"] = round(r, 1)
        out["x"] = round(_clamp(ocx, EDGE_MIN + r, EDGE_MAX - r), 1)
        out["y"] = round(_clamp(ocy, EDGE_MIN + r, EDGE_MAX - r), 1)
    elif k in ("box", "type", "highlight"):
        nx = _clamp(ox - 8.0, EDGE_MIN, EDGE_MAX - 10.0)
        ny = _clamp(oy - 6.0, EDGE_MIN, EDGE_MAX - 10.0)
        nw = _clamp(ow + 16.0, 10.0, EDGE_MAX - nx)
        nh = _clamp(oh + 12.0, 10.0, EDGE_MAX - ny)
        out["x"], out["y"], out["w"], out["h"] = round(nx, 1), round(ny, 1), round(nw, 1), round(nh, 1)
    return out


def verify_and_snap_marks(
    marks: list[dict[str, Any]],
    img_path: str | None,
    *,
    ocr_lines: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Verify VLM marks against OCR text; snap misaligned marks to matching controls or drop contradictions."""
    if not marks:
        return marks
    lines = ocr_lines if ocr_lines is not None else extract_ocr_lines(img_path)
    if not lines:
        return marks

    out: list[dict[str, Any]] = []
    for m in marks:
        k = m.get("kind")
        if k not in ("box", "type", "highlight", "click", "circle"):
            out.append(m)
            continue
        lbl = f"{m.get('label', '')} {m.get('value', '')}".strip()
        has_quoted = bool(re.search(r"'[^']{1,40}'", lbl))
        toks = _tokens(lbl, prefer_quoted=True)
        if not toks:
            out.append(m)
            continue

        want_input = any(w in lbl.lower() for w in ("input", "field"))
        reject_long = k in ("click", "circle")
        x0, y0, x1, y1, cx, cy = _mark_bounds(m)
        local_lines = [
            ln
            for ln in lines
            if float(ln["x"]) <= x1 + 45.0
            and (float(ln["x"]) + float(ln["w"])) >= x0 - 45.0
            and float(ln["y"]) <= y1 + 45.0
            and (float(ln["y"]) + float(ln["h"])) >= y0 - 45.0
        ]

        best_local: tuple[float, float, dict[str, Any]] | None = None
        for ln in local_lines:
            f1, _rec, _prec, _ = _match_score(toks, ln["text"], reject_long=reject_long)
            dist = math.hypot(float(ln["cx"]) - cx, float(ln["cy"]) - cy)
            if best_local is None or (f1, -dist) > (best_local[0], best_local[1]):
                best_local = (f1, -dist, ln)

        if best_local is not None and best_local[0] >= 0.55:
            out.append(_snap_mark_to_line(m, best_local[2], lines, want_input))
            continue

        best_global: tuple[float, bool, float, float, float, dict[str, Any]] | None = None
        for ln in lines:
            if _is_chrome(ln):
                continue
            f1, rec, prec, exact = _match_score(toks, ln["text"], reject_long=reject_long)
            dist = math.hypot(float(ln["cx"]) - cx, float(ln["cy"]) - cy)
            cand = (f1, exact, rec, prec, -dist, ln)
            if best_global is None or (cand[0], cand[1], cand[4]) > (best_global[0], best_global[1], best_global[4]):
                best_global = cand

        if best_global is not None and (
            best_global[0] >= 0.60
            or (has_quoted and best_global[2] == 1.0 and best_global[3] >= 0.5)
            or (best_global[1] and best_global[0] >= 0.40)
        ):
            out.append(_snap_mark_to_line(m, best_global[5], lines, want_input))
        # Strict trust rule: never leave an unverified mark on the screenshot
    return out


def frame_matches_ocr(
    ev: dict[str, Any],
    img_path: str | None,
    *,
    ocr_lines: list[dict[str, Any]] | None = None,
) -> bool:
    """Return False if a frame claims to be a terminal but OCR + brightness show a PowerPoint slide."""
    app = str(ev.get("app_name") or ev.get("topic") or "").lower()
    is_term_claim = str(ev.get("kind") or "").upper() == "TERMINAL" or any(
        t in app for t in ("prompt", "terminal", "powershell")
    )
    if not is_term_claim:
        return True
    if ocr_lines is None:
        if not img_path or not Path(img_path).is_file():
            return True
        try:
            from PIL import Image, ImageStat

            with Image.open(img_path) as im:
                if ImageStat.Stat(im.convert("L")).mean[0] <= 190.0:
                    return True
        except Exception:
            return True
        lines = extract_ocr_lines(img_path)
    else:
        lines = ocr_lines
    if not lines:
        return True
    joined = " ".join(ln["text"].lower() for ln in lines)
    ppt_hits = sum(1 for k in ("autosave", "present in teams", "slide ", "binus") if k in joined)
    return ppt_hits < 2
