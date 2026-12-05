"""Deduplicated keyframe extractor for lecture GUI actions and whiteboard drawings."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Keyframe:
    """A unique visual state captured from a lecture recording."""

    source_video: str
    frame_index: int
    timestamp_sec: float
    change_score: float
    image_path: str
    prev_image_path: str | None = None


def _frame_signature(frame: Any, cv2: Any, np: Any) -> Any:
    """Downscale and lightly blur grayscale frame to suppress video compression noise."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (3, 3), 0)
    return blurred.astype(np.float32) / 255.0


def _compute_visual_diff(
    curr: Any,
    prev: Any,
    np: Any,
    grid_rows: int = 6,
    grid_cols: int = 8,
    ignore_pip_corner: bool = True,
) -> tuple[float, float]:
    """Return (global_mean_l1, max_tile_l1) to catch both slide flips and small UI/board edits."""
    abs_diff = np.abs(curr - prev)
    global_diff = float(np.mean(abs_diff))
    h, w = abs_diff.shape
    tile_h = max(1, h // grid_rows)
    tile_w = max(1, w // grid_cols)
    trimmed = abs_diff[: tile_h * grid_rows, : tile_w * grid_cols]
    tiles = trimmed.reshape(grid_rows, tile_h, grid_cols, tile_w)
    tile_means = tiles.mean(axis=(1, 3))
    if ignore_pip_corner and grid_rows >= 4 and grid_cols >= 4:
        # Suppress top-right lecturer webcam PiP movement from triggering UI keyframes
        tile_means = tile_means.copy()
        tile_means[:2, -2:] = 0.0
    max_tile_diff = float(np.max(tile_means))
    return global_diff, max_tile_diff


def _extract_keyframes_ffmpeg(
    vpath: Path,
    out: Path,
    *,
    sample_fps: float,
    diff_threshold: float,
    min_gap_sec: float,
) -> list[Keyframe]:
    """Zero-OpenCV fallback using ffmpeg scene-change detection for cloud sandboxes."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Neither OpenCV (cv2) nor ffmpeg is available to extract keyframes.")

    scene_thresh = max(0.02, min(0.4, diff_threshold))
    raw_pattern = str(out / f"{vpath.stem}_ff_%04d.png")
    vf = f"fps={max(0.1, sample_fps)},select='eq(n,0)+gt(scene,{scene_thresh:.3f})',showinfo"
    proc = subprocess.run(
        [ffmpeg, "-y", "-i", str(vpath), "-vf", vf, "-fps_mode", "vfr", raw_pattern],
        capture_output=True,
        text=True,
        check=True,
    )

    pts_list = [float(m.group(1)) for m in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", proc.stderr)]
    raw_files = sorted(out.glob(f"{vpath.stem}_ff_*.png"))
    kept: list[Keyframe] = []
    last_kept_ts = -min_gap_sec
    last_kept_path: str | None = None

    for idx, src_png in enumerate(raw_files):
        ts = pts_list[idx] if idx < len(pts_list) else idx / max(0.1, sample_fps)
        if kept and (ts - last_kept_ts) < min_gap_sec:
            src_png.unlink(missing_ok=True)
            continue
        target = out / f"{vpath.stem}_kf_{len(kept) + 1:04d}_{int(ts)}s.png"
        src_png.replace(target)
        kept.append(
            Keyframe(
                source_video=vpath.name,
                frame_index=idx,
                timestamp_sec=round(ts, 2),
                change_score=round(1.0 if not kept else scene_thresh, 4),
                image_path=str(target),
                prev_image_path=last_kept_path,
            )
        )
        last_kept_ts = ts
        last_kept_path = str(target)
    return kept


def extract_unique_keyframes(
    video_path: str | Path,
    output_dir: str | Path,
    sample_fps: float = 1.0,
    diff_threshold: float = 0.045,
    patch_threshold: float = 0.08,
    min_gap_sec: float = 2.0,
) -> list[Keyframe]:
    """Sample a video and save frames where global scene or a local UI/board tile changed."""
    vpath = Path(video_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    try:
        import cv2
        import numpy as np
    except ImportError:
        return _extract_keyframes_ffmpeg(
            vpath,
            out,
            sample_fps=sample_fps,
            diff_threshold=diff_threshold,
            min_gap_sec=min_gap_sec,
        )

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vpath}")

    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(native_fps / max(0.1, sample_fps))))
        prev_sig: Any = None
        last_kept_ts = -min_gap_sec
        last_kept_path: str | None = None
        frame_idx = 0
        kept: list[Keyframe] = []

        while True:
            # grab() skips decoding skipped frames, making 2+ hour lecture scans much faster
            if not cap.grab():
                break
            if frame_idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                ts = frame_idx / native_fps
                sig = _frame_signature(frame, cv2, np)

                if prev_sig is None:
                    global_diff, patch_diff = 1.0, 1.0
                else:
                    global_diff, patch_diff = _compute_visual_diff(sig, prev_sig, np)

                triggered = global_diff >= diff_threshold or patch_diff >= patch_threshold
                if triggered and (ts - last_kept_ts) >= min_gap_sec:
                    filename = f"{vpath.stem}_kf_{len(kept) + 1:04d}_{int(ts)}s.png"
                    target = out / filename
                    cv2.imwrite(str(target), frame)
                    score = max(global_diff, patch_diff)
                    kept.append(
                        Keyframe(
                            source_video=vpath.name,
                            frame_index=frame_idx,
                            timestamp_sec=round(ts, 2),
                            change_score=round(score, 4),
                            image_path=str(target),
                            prev_image_path=last_kept_path,
                        )
                    )
                    prev_sig = sig
                    last_kept_ts = ts
                    last_kept_path = str(target)
            frame_idx += 1
        return kept
    finally:
        cap.release()
