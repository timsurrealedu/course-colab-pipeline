"""Unit tests for localized keyframe detection, VLM parsing, timeline bundling, and Colab notebook."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from course_pipeline.bundle_builder import build_course_bundle, parse_vlm_response
from course_pipeline.metro_export import export_to_metro_guide
from course_pipeline.qa_index import build_course_index, query_course_index
from course_pipeline.video_frames import extract_unique_keyframes


class TestMultimodalPipeline(unittest.TestCase):
    def test_detects_small_localized_ui_and_whiteboard_changes(self) -> None:
        """A small UI popup / whiteboard stroke (~2% of full screen) triggers patch_threshold."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            video_path = tmp / "ui_demo.mp4"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (640, 360))

            base = np.full((360, 640, 3), 245, dtype=np.uint8)
            edited = base.copy()
            # Draw a compact dark dropdown / whiteboard box inside one 80x60 tile (~1.6% of total pixels)
            cv2.rectangle(edited, (20, 20), (85, 70), (20, 20, 20), -1)

            for _ in range(15):  # 3s base state
                writer.write(base)
            for _ in range(15):  # 3s localized UI/board edit
                writer.write(edited)
            writer.release()

            kfs = extract_unique_keyframes(
                video_path,
                tmp / "kf",
                sample_fps=1.0,
                diff_threshold=0.10,  # deliberately high global threshold
                patch_threshold=0.08,
                min_gap_sec=2.0,
            )
            self.assertEqual(len(kfs), 2)
            self.assertIsNone(kfs[0].prev_image_path)
            self.assertEqual(kfs[1].prev_image_path, kfs[0].image_path)

    def test_parse_vlm_response_json_fenced_and_fallback(self) -> None:
        fenced = (
            "```json\n"
            '{"kind": "WHITEBOARD", "app_or_topic": "Bayes Rule", '
            '"summary": "Derived posterior", "details": "P(A|B) = P(B|A)P(A)/P(B)", '
            '"key_concept": "Bayes Theorem"}\n'
            "```"
        )
        parsed = parse_vlm_response(fenced)
        self.assertEqual(parsed["kind"], "WHITEBOARD")
        self.assertEqual(parsed["app_or_topic"], "Bayes Rule")
        self.assertIn("P(A|B)", parsed["details"])
        self.assertEqual(parsed["key_concept"], "Bayes Theorem")

        fallback = parse_vlm_response("GUI_DEMO: Clicked Run -> Build Project in VS Code")
        self.assertEqual(fallback["kind"], "GUI_DEMO")
        self.assertIn("VS Code", fallback["details"])

    def test_build_bundle_splits_two_hour_lecture_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "wb.png"
            cv2.imwrite(str(img_path), np.zeros((120, 160, 3), dtype=np.uint8))

            slides = [
                {
                    "source_file": "week1.pptx",
                    "slide_number": 1,
                    "title": "Gradient Descent",
                    "body_lines": ["Minimize loss via iterative steps."],
                    "speaker_notes": "Explain learning rate.",
                }
            ]
            # 2.5 hours (9000s) of events across one long recording
            transcripts = [
                {"source_video": "lecture_01.mp4", "start_sec": 30.0, "end_sec": 40.0, "text": "Intro to optimization."},
                {"source_video": "lecture_01.mp4", "start_sec": 3800.0, "end_sec": 3810.0, "text": "Stochastic mini-batches."},
                {"source_video": "lecture_01.mp4", "start_sec": 8400.0, "end_sec": 8415.0, "text": "Momentum and Adam."},
            ]
            gui_steps = [
                {
                    "source_video": "lecture_01.mp4",
                    "timestamp_sec": 3820.0,
                    "app_name": "JupyterLab",
                    "instructions": "Run cell 4 with lr=0.01.",
                    "summary": "Tuned learning rate.",
                    "key_concept": "Learning Rate",
                    "image_path": str(img_path),
                }
            ]
            whiteboards = [
                {
                    "source_video": "lecture_01.mp4",
                    "timestamp_sec": 8410.0,
                    "topic": "Adam Update Rule",
                    "transcription": "m_t = beta1 * m_{t-1} + (1 - beta1) * g_t",
                    "summary": "Momentum moving average.",
                    "key_concept": "Adam Optimizer",
                    "image_path": str(img_path),
                }
            ]

            bundle = build_course_bundle(
                course_title="Machine Learning",
                course_slug="ml-2026",
                slides=slides,
                transcript_segments=transcripts,
                gui_steps=gui_steps,
                whiteboards=whiteboards,
            )
            self.assertEqual(len(bundle["modules"]), 2)
            self.assertEqual(bundle["modules"][0]["name"], "Slide Decks")
            self.assertGreaterEqual(len(bundle["modules"][1]["stations"]), 3)

            db_path = build_course_index(bundle, tmp / "course_kb.sqlite")
            hits = query_course_index(db_path, "Adam")
            self.assertTrue(any(h["kind"] == "whiteboard" for h in hits))

            guide_dir = export_to_metro_guide(bundle, tmp / "ml-2026")
            self.assertTrue((guide_dir / "guide.json").is_file())
            self.assertTrue((guide_dir / "content.html").is_file())
            self.assertTrue((guide_dir / "assets" / "gui-001.png").is_file())
            self.assertTrue((guide_dir / "assets" / "board-002.png").is_file())

    def test_colab_notebook_is_valid_nbformat_v4(self) -> None:
        nb_path = Path(__file__).resolve().parents[1] / "colab" / "process_course_folder.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)
        joined_src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("patch_threshold", joined_src)
        self.assertIn("parse_vlm_response", joined_src)
        self.assertIn("build_course_bundle", joined_src)


if __name__ == "__main__":
    unittest.main()
