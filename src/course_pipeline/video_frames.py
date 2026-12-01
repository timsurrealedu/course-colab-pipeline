"""Deduplicated keyframe extractor for lecture GUI actions and whiteboard drawings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Keyframe:
    """A unique visual state captured from a lecture recording."""

    source_video: str
    frame_index: int
    timestamp_sec: float
    change_score: float
    image_path: str


def extract_unique_keyframes(
    video_path: str | Path,
    output_dir: str | Path,
    sample_fps: float = 1.0,
    diff_threshold: float = 0.045,
    min_gap_sec: float = 2.0,
) -> list[Keyframe]:
    """Sample a video and save only frames whose visual content meaningfully changed."""
    vpath = Path(video_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vpath}")

    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(native_fps / max(0.1, sample_fps))))
        prev_thumb: np.ndarray | None = None
        last_kept_ts = -min_gap_sec
        frame_idx = 0
        kept: list[Keyframe] = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                ts = frame_idx / native_fps
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                thumb = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

                if prev_thumb is None:
                    diff = 1.0
                else:
                    # Normalized L1 difference captures subtle GUI menus and whiteboard stroke additions
                    diff = float(np.mean(np.abs(thumb - prev_thumb)))

                if diff >= diff_threshold and (ts - last_kept_ts) >= min_gap_sec:
                    filename = f"{vpath.stem}_kf_{len(kept) + 1:04d}_{int(ts)}s.png"
                    target = out / filename
                    cv2.imwrite(str(target), frame)
                    kept.append(
                        Keyframe(
                            source_video=vpath.name,
                            frame_index=frame_idx,
                            timestamp_sec=round(ts, 2),
                            change_score=round(diff, 4),
                            image_path=str(target),
                        )
                    )
                    prev_thumb = thumb
                    last_kept_ts = ts
            frame_idx += 1
        return kept
    finally:
        cap.release()
