"""Unit tests for zero-cv2 ffmpeg fallback and Gemini App Tasks task_entry CLI."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from course_pipeline.task_entry import main as task_main
from course_pipeline.video_frames import extract_unique_keyframes


def _make_scene_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 180))
    frame_a = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.putText(frame_a, "Menu -> Run", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    frame_b = np.full((180, 320, 3), 245, dtype=np.uint8)
    cv2.rectangle(frame_b, (40, 40), (260, 140), (20, 20, 20), -1)
    for _ in range(15):
        writer.write(frame_a)
    for _ in range(15):
        writer.write(frame_b)
    writer.release()


class TestTaskEntry(unittest.TestCase):
    def test_ffmpeg_fallback_when_cv2_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid = tmp / "demo.mp4"
            _make_scene_video(vid)

            with patch.dict(sys.modules, {"cv2": None}):
                kfs = extract_unique_keyframes(vid, tmp / "ff_kf", sample_fps=1.0, diff_threshold=0.05, min_gap_sec=1.0)
            self.assertGreaterEqual(len(kfs), 1)
            self.assertTrue(Path(kfs[0].image_path).is_file())
            self.assertIsNone(kfs[0].prev_image_path)

    def test_extract_build_from_annotations_and_from_bundle(self) -> None:
        metro_repo = Path(__file__).resolve().parents[3] / "Apps" / "metrostudyguide"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_dir = tmp / "in"
            out_dir = tmp / "work"
            in_dir.mkdir()
            _make_scene_video(in_dir / "lab1.mp4")

            rc = task_main(["extract", "--input-dir", str(in_dir), "--out-dir", str(out_dir), "--sample-fps", "1.0"])
            self.assertEqual(rc, 0)
            manifest_path = out_dir / "task_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["recommended_mode"], "native_vision")
            self.assertGreaterEqual(len(manifest["keyframes"]), 1)

            kf0 = manifest["keyframes"][0]
            ann_path = out_dir / "vlm_results.jsonl"
            ann_path.write_text(
                json.dumps({
                    "source_video": kf0["source_video"],
                    "timestamp_sec": kf0["timestamp_sec"],
                    "image_path": kf0["image_path"],
                    "kind": "GUI_DEMO",
                    "app_or_topic": "PowerSim",
                    "action_title": "Run PowerSim solver",
                    "summary": "Click Run to start the transient solver.",
                    "details": "Click Menu -> Run in PowerSim.",
                    "key_concept": "Transient Solver",
                    "cmd": "python manage.py runserver",
                    "trap": "Activate conda environment first.",
                    "marks": [{"kind": "box", "label": "Run", "box_2d": [100, 100, 300, 320], "role": "c"}],
                }) + "\n",
                encoding="utf-8",
            )

            html_out = tmp / "final.html"
            rc_bld = task_main([
                "build",
                "--out-dir", str(out_dir),
                "--title", "PowerSim Lab",
                "--slug", "powersim-lab",
                "--from-annotations", str(ann_path),
                "--manifest", str(manifest_path),
                "--metro-dir", str(metro_repo),
                "--html-out", str(html_out),
            ])
            self.assertEqual(rc_bld, 0)
            self.assertTrue(html_out.is_file())
            self.assertIn("data:image/webp;base64,", html_out.read_text(encoding="utf-8"))

            # Mode 1: rebuild directly from course_bundle.json
            html_out2 = tmp / "from_bundle.html"
            rc_bun = task_main([
                "build",
                "--from-bundle", str(out_dir / "course_bundle.json"),
                "--out-dir", str(tmp / "work2"),
                "--title", "PowerSim Lab",
                "--slug", "powersim-lab",
                "--metro-dir", str(metro_repo),
                "--html-out", str(html_out2),
            ])
            self.assertEqual(rc_bun, 0)
            self.assertTrue(html_out2.is_file())

    def test_colab_link_subcommand(self) -> None:
        rc = task_main(["colab-link", "--course-dir", "MyDrive/Courses/AI", "--title", "AI", "--slug", "ai-uas"])
        self.assertEqual(rc, 0)
        rc2 = task_main([
            "colab-link",
            "--course", "comphys",
            "--stream", "labvids",
            "--source-link", "https://drive.google.com/drive/folders/1qpfoBVcYqWyrfX0HSCC27mf1gkK_Fkoh",
            "--title", "Computational Physics Lab",
            "--slug", "comphys-lab",
            "--scan-stream-only",
        ])
        self.assertEqual(rc2, 0)


if __name__ == "__main__":
    unittest.main()
