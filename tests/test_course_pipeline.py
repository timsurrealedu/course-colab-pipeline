"""End-to-end tests for PPTX extraction, keyframe diffing, SQLite Q&A, and MetroStudyGuide export."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from course_pipeline.metro_export import export_to_metro_guide
from course_pipeline.pptx_extract import extract_pptx_text
from course_pipeline.qa_index import build_course_index, query_course_index
from course_pipeline.video_frames import extract_unique_keyframes


def build_synthetic_pptx(path: Path) -> None:
    """Create a minimal valid OOXML .pptx file with 1 slide and speaker notes."""
    slide_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody>"
        "<a:p><a:r><a:t>Binary Search Trees</a:t></a:r></a:p>"
        "<a:p><a:r><a:t>Left subtree is smaller, right subtree is larger.</a:t></a:r></a:p>"
        "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
    )
    notes_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody>"
        "<a:p><a:r><a:t>Remind students about duplicate keys.</a:t></a:r></a:p>"
        "</p:txBody></p:sp></p:spTree></p:cSld></p:notes>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", slide_xml)
        zf.writestr("ppt/notesSlides/notesSlide1.xml", notes_xml)


def build_synthetic_video(path: Path) -> None:
    """Create a synthetic MP4 with two distinct GUI/whiteboard scenes separated by steady frames."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 180))
    frame_a = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.putText(frame_a, "Menu -> File -> Export", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    frame_b = np.full((180, 320, 3), 240, dtype=np.uint8)
    cv2.line(frame_b, (20, 40), (280, 140), (10, 10, 10), 3)

    for _ in range(15):  # 3 seconds of scene A
        writer.write(frame_a)
    for _ in range(15):  # 3 seconds of scene B
        writer.write(frame_b)
    writer.release()


class TestCoursePipeline(unittest.TestCase):
    def test_end_to_end_pipeline_and_metro_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pptx_path = tmp / "week1.pptx"
            mp4_path = tmp / "lecture1.mp4"
            build_synthetic_pptx(pptx_path)
            build_synthetic_video(mp4_path)

            slides = extract_pptx_text(pptx_path)
            self.assertEqual(len(slides), 1)
            self.assertEqual(slides[0].title, "Binary Search Trees")
            self.assertIn("duplicate keys", slides[0].speaker_notes)

            keyframes = extract_unique_keyframes(mp4_path, tmp / "kf", sample_fps=1.0, min_gap_sec=2.0)
            self.assertEqual(len(keyframes), 2)

            bundle = {
                "course_title": "Data Structures Demo",
                "course_slug": "ds-demo-2026",
                "modules": [
                    {
                        "name": "Trees",
                        "stations": [
                            {
                                "short": "BST Basics",
                                "title": "Binary Search Trees",
                                "bigidea": "Ordered trees split smaller keys left and larger keys right.",
                                "term": "Binary Search Tree",
                                "term_desc": "Every node keeps left descendants smaller and right descendants larger.",
                                "example": "Looking up a word in a sorted dictionary.",
                                "slides": [
                                    {
                                        "source_file": slides[0].source_file,
                                        "slide_number": slides[0].slide_number,
                                        "title": slides[0].title,
                                        "body_lines": slides[0].body_lines,
                                        "speaker_notes": slides[0].speaker_notes,
                                    }
                                ],
                                "gui_steps": [
                                    {
                                        "source_video": keyframes[0].source_video,
                                        "timestamp_sec": keyframes[0].timestamp_sec,
                                        "app_name": "TreeViz",
                                        "action_title": "Export tree JSON from File menu",
                                        "instructions": "Click File -> Export to save tree JSON.",
                                        "cmd": "treeviz --export bst.json",
                                        "trap": "Save before closing TreeViz or edits are lost.",
                                        "marks": [
                                            {"kind": "box", "label": "File -> Export", "box_2d": [120, 40, 260, 220], "role": "c"}
                                        ],
                                        "hotspot": {
                                            "q": "Click the menu item that saves tree JSON.",
                                            "box_2d": [120, 40, 260, 220],
                                            "ok": "Correct — File -> Export writes the JSON.",
                                            "hint": "Look at the top-left menu bar.",
                                        },
                                        "image_path": keyframes[0].image_path,
                                    }
                                ],
                                "whiteboards": [
                                    {
                                        "source_video": keyframes[1].source_video,
                                        "timestamp_sec": keyframes[1].timestamp_sec,
                                        "topic": "BST Insertion",
                                        "action_title": "Place 42 in left subtree of 50",
                                        "transcription": "Insert 42 under root 50.",
                                        "marks": [
                                            {"kind": "circle", "label": "Node 42", "box_2d": [320, 180, 440, 300], "role": "r"}
                                        ],
                                        "image_path": keyframes[1].image_path,
                                    }
                                ],
                                "verbatim": [
                                    {"source_video": "lecture1.mp4", "start_sec": 12.0, "end_sec": 16.0, "text": "Always check duplicate keys explicitly."}
                                ],
                            }
                        ],
                    }
                ],
                "slides": [{"source_file": slides[0].source_file, "slide_number": 1, "title": slides[0].title, "body_lines": slides[0].body_lines, "speaker_notes": slides[0].speaker_notes}],
                "gui_steps": [{"source_video": keyframes[0].source_video, "timestamp_sec": keyframes[0].timestamp_sec, "app_name": "TreeViz", "instructions": "Click File -> Export to save tree JSON.", "cmd": "treeviz --export bst.json", "image_path": keyframes[0].image_path}],
                "whiteboards": [{"source_video": keyframes[1].source_video, "timestamp_sec": keyframes[1].timestamp_sec, "topic": "BST Insertion", "transcription": "Insert 42 under root 50.", "image_path": keyframes[1].image_path}],
                "transcript_segments": [{"source_video": "lecture1.mp4", "start_sec": 12.0, "end_sec": 16.0, "text": "Always check duplicate keys explicitly."}],
            }

            db_path = build_course_index(bundle, tmp / "course_kb.sqlite")
            hits = query_course_index(db_path, "Export")
            self.assertTrue(any(h["kind"] == "gui_step" for h in hits))
            cmd_hits = query_course_index(db_path, "treeviz")
            self.assertTrue(any(h["kind"] == "gui_step" for h in cmd_hits))

            guide_dir = export_to_metro_guide(bundle, tmp / "ds-demo-2026")
            self.assertTrue((guide_dir / "assets" / "gui-001.webp").is_file())
            self.assertTrue((guide_dir / "assets" / "board-002.webp").is_file())

            visuals_js = (guide_dir / "visuals.js").read_text(encoding="utf-8")
            content_html = (guide_dir / "content.html").read_text(encoding="utf-8")
            self.assertIn('Kit.gui("k-1-1"', visuals_js)
            self.assertIn("treeviz --export bst.json", visuals_js)
            self.assertNotIn("Exam Depth captures below", content_html)
            self.assertNotIn("Exam Depth captures below", visuals_js)

            metro_tools = Path(__file__).resolve().parents[3] / "Apps" / "metrostudyguide" / "tools"
            check_proc = subprocess.run([sys.executable, str(metro_tools / "check.py"), str(guide_dir)], capture_output=True, text=True)
            self.assertEqual(check_proc.returncode, 0, msg=check_proc.stdout + check_proc.stderr)
            self.assertNotIn("WARNING", check_proc.stdout)

            audit_proc = subprocess.run(
                [sys.executable, str(metro_tools / "audit_marks.py"), str(guide_dir), "--out", str(tmp / "audit")],
                capture_output=True,
                text=True,
            )
            self.assertEqual(audit_proc.returncode, 0, msg=audit_proc.stdout + audit_proc.stderr)

            build_proc = subprocess.run([sys.executable, str(metro_tools / "build.py"), str(guide_dir)], capture_output=True, text=True)
            self.assertEqual(build_proc.returncode, 0, msg=build_proc.stdout + build_proc.stderr)
            out_html = guide_dir / "out" / "ds-demo-2026.html"
            self.assertTrue(out_html.is_file())
            self.assertIn("data:image/webp;base64,", out_html.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
