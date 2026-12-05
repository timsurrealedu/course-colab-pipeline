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

    def test_parse_vlm_response_normalizes_and_clamps_marks(self) -> None:
        grounded = json.dumps({
            "kind": "GUI_DEMO",
            "app_or_topic": "Excel",
            "action_title": "Enter resistor value in E1",
            "summary": "Sets R1 = 2 ohm in cell E1.",
            "details": "Select E1 and type Resistor_load1.",
            "key_concept": "Load Resistor",
            "cmd": "Resistor_load1",
            "trap": "Do not leave E1 blank.",
            "marks": [
                {"kind": "box", "label": "Cell E1", "box_2d": [0, 0, 80, 120], "role": "v"},
                {"kind": "circle", "label": "Run", "box_2d": [940, 940, 1000, 1000]},
                {"kind": "box", "label": "Degenerate", "box_2d": [10, 10, 12, 12]},
                {"kind": "arrow", "label": "Flow", "from": [5, 500], "to": [995, 500]},
            ],
            "hotspot": {"q": "Click Cell E1", "box_2d": [0, 0, 80, 120], "ok": "Yes", "hint": "Top left"},
            "check": {"q": "Which column holds load?", "correct": "Column E", "wrong": "Column A"},
        })
        parsed = parse_vlm_response(grounded)
        self.assertEqual(parsed["cmd"], "Resistor_load1")
        self.assertEqual(parsed["trap"], "Do not leave E1 blank.")
        # Degenerate 2x2 box dropped; 3 marks remain
        self.assertEqual(len(parsed["marks"]), 3)
        box_m, circ_m, arr_m = parsed["marks"]
        self.assertGreaterEqual(box_m["x"], 12.0)
        self.assertGreaterEqual(box_m["y"], 12.0)
        self.assertLessEqual(circ_m["x"] + circ_m["r"], 988.0)
        self.assertLessEqual(circ_m["y"] + circ_m["r"], 988.0)
        self.assertEqual(arr_m["from"][0], 12.0)
        self.assertEqual(arr_m["to"][0], 988.0)
        self.assertIsNotNone(parsed["hotspot"])
        self.assertGreaterEqual(parsed["hotspot"]["target"][0], 12.0)
        self.assertEqual(parsed["check"]["correct"], "Column E")

    def test_build_bundle_splits_two_hour_lecture_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "gui.png"
            wb_path = tmp / "wb.png"
            cv2.imwrite(str(img_path), np.zeros((120, 160, 3), dtype=np.uint8))
            cv2.imwrite(str(wb_path), np.full((120, 160, 3), 240, dtype=np.uint8))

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
                    "image_path": str(wb_path),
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
            self.assertTrue((guide_dir / "assets" / "gui-001.webp").is_file())
            self.assertTrue((guide_dir / "assets" / "board-002.webp").is_file())
            vis_txt = (guide_dir / "visuals.js").read_text(encoding="utf-8")
            self.assertTrue("Kit.gui(" in vis_txt or "Kit.board(" in vis_txt)
            self.assertNotIn("Exam Depth captures below", (guide_dir / "content.html").read_text(encoding="utf-8"))

    def test_colab_notebook_is_valid_nbformat_v4(self) -> None:
        nb_path = Path(__file__).resolve().parents[1] / "colab" / "process_course_folder.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)
        joined_src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("patch_threshold", joined_src)
        self.assertIn("build_vlm_keyframe_prompt", joined_src)
        self.assertIn("parse_vlm_response", joined_src)
        self.assertIn("build_course_bundle", joined_src)
        self.assertIn("audit_marks.py", joined_src)
        self.assertIn("STREAM_KIND", joined_src)
        self.assertIn("SOURCE_LINK", joined_src)
        self.assertIn("sync_public_folder", joined_src)
        self.assertIn("gdown", joined_src)

    def test_every_lab_video_topic_identifies_source_session(self) -> None:
        """Even when >6 lab videos are batched into fewer modules, each topic identifies its exact session video."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "gui.png"
            cv2.imwrite(str(img_path), np.zeros((120, 160, 3), dtype=np.uint8))

            gui_steps = []
            transcripts = []
            for idx in range(1, 9):  # 8 session videos -> forces batching across 6 modules
                vname = f"Lab_Session_{idx:02d}.mp4"
                transcripts.append({
                    "source_video": vname,
                    "start_sec": 10.0,
                    "end_sec": 25.0,
                    "text": f"Session {idx} explanation.",
                })
                gui_steps.append({
                    "source_video": vname,
                    "timestamp_sec": 12.0,
                    "app_name": "PPE",
                    "action_title": f"Run circuit {idx}",
                    "instructions": f"Inspect circuit {idx}.",
                    "summary": f"Runs circuit {idx}.",
                    "key_concept": f"Circuit {idx}",
                    "marks": [{"kind": "box", "label": "Run", "x": 100, "y": 100, "w": 200, "h": 100, "role": "c"}],
                    "image_path": str(img_path),
                })

            bundle = build_course_bundle("ComPhys Lab", "comphys-lab", [], transcripts, gui_steps, [])
            stations = [s for m in bundle["modules"] for s in m["stations"]]
            self.assertEqual(len(stations), 8)
            for idx, stn in enumerate(stations, start=1):
                self.assertEqual(stn["source_video"], f"Lab_Session_{idx:02d}.mp4")
                self.assertEqual(stn["session_label"], f"Lab_Session_{idx:02d}")

            guide_dir = export_to_metro_guide(bundle, tmp / "comphys-lab")
            content_html = (guide_dir / "content.html").read_text(encoding="utf-8")
            quiz_items = json.loads((guide_dir / "quiz.json").read_text(encoding="utf-8"))
            flash_items = json.loads((guide_dir / "flash.json").read_text(encoding="utf-8"))

            for idx in range(1, 9):
                self.assertIn(f'data-tag="Lab_Session_{idx:02d}"', content_html)
                self.assertIn(f"<b>Session video:</b> <code>Lab_Session_{idx:02d}.mp4</code>", content_html)
            self.assertEqual([q["src"] for q in quiz_items], [f"Lab_Session_{i:02d}" for i in range(1, 9)])
            self.assertTrue(all(f"Lab_Session_{i:02d}" in flash_items[i - 1]["f"] for i in range(1, 9)))


if __name__ == "__main__":
    unittest.main()
