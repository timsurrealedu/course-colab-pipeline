"""Tests for transcript-first 3-pass video understanding and cross-session synthesis."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from course_pipeline.bundle_builder import (
    build_course_bundle,
    build_transcript_window,
    build_vlm_keyframe_prompt,
    find_chapter_context,
    parse_vlm_response,
    vlm_records_to_events,
)
from course_pipeline.metro_export import export_to_metro_guide
from course_pipeline.synthesizer import build_course_context, synthesize_bundle
from course_pipeline.task_entry import main as task_main


class TestVideoUnderstanding(unittest.TestCase):
    def test_transcript_window_preserves_live_speech_under_long_before_context(self) -> None:
        segs = [
            {"source_video": "lab1.mp4", "start_sec": 5.0, "end_sec": 25.0, "text": "EARLY_FILLER " * 60},
            {"source_video": "lab1.mp4", "start_sec": 45.0, "end_sec": 65.0, "text": "STRADDLING_LIVE_EXPLANATION"},
            {"source_video": "lab1.mp4", "start_sec": 66.0, "end_sec": 85.0, "text": "AFTER_ACTION_DETAIL"},
        ]
        win = build_transcript_window(segs, "lab1.mp4", timestamp_sec=50.0, before_sec=45.0, after_sec=45.0)
        self.assertIn("[Before]:", win)
        self.assertIn("[At/After]:", win)
        self.assertIn("STRADDLING_LIVE_EXPLANATION", win)
        self.assertIn("AFTER_ACTION_DETAIL", win)
        # Oldest filler is trimmed at before_chars=600 without touching At/After
        self.assertLessEqual(len(win.split("[At/After]:")[0]), 630)

    def test_vlm_prompt_respects_mode_and_omits_imperative_bias(self) -> None:
        ctx = {
            "videos": {
                "lab1.mp4": {
                    "chapters": [
                        {
                            "start_sec": 0,
                            "end_sec": 300,
                            "title": "Inspecting resistor_ckt.csv",
                            "mode": "file_inspection",
                            "brief": "Lecturer opens pre-made read-only CSV.",
                            "skip_vlm": False,
                        },
                        {
                            "start_sec": 301,
                            "end_sec": 600,
                            "title": "Running PPE simulation",
                            "mode": "student_workflow",
                            "brief": "Students run the solver.",
                            "skip_vlm": False,
                        },
                    ]
                }
            },
            "files_and_syntax": [{"name": "resistor_ckt.csv", "role": "read_only_provided"}],
            "environments": [{"canonical_cmd": "conda activate computational_physics"}],
        }
        ch_inspect = find_chapter_context(ctx, "lab1.mp4", 120.0)
        p_inspect = build_vlm_keyframe_prompt(
            "[At/After]: Open resistor_ckt.csv to see ComponentType_ComponentName.",
            has_prev=True,
            source_video="lab1.mp4",
            timestamp_sec=120.0,
            chapter_context=ch_inspect,
        )
        self.assertNotIn("imperative step title", p_inspect)
        self.assertNotIn('"hotspot"', p_inspect)
        self.assertIn("read_only_provided", p_inspect)
        self.assertIn("observed_change", p_inspect)

        ch_work = find_chapter_context(ctx, "lab1.mp4", 400.0)
        p_work = build_vlm_keyframe_prompt("Click Run", source_video="lab1.mp4", timestamp_sec=400.0, chapter_context=ch_work)
        self.assertIn('"hotspot"', p_work)

    def test_parse_and_convert_perception_and_legacy_schemas(self) -> None:
        new_raw = json.dumps({
            "kind": "GUI_INSPECTION",
            "app_or_topic": "Excel - resistor_ckt.csv",
            "observed_change": "Displays VoltageSource_acsource and Resistor_feeder columns.",
            "ocr_cmd_or_values": "VoltageSource_acsource",
            "is_presenter_local": False,
            "marks": [{"kind": "box", "label": "Component cell", "box_2d": [100, 100, 200, 300], "role": "v"}],
        })
        term_raw = json.dumps({
            "kind": "TERMINAL",
            "app_or_topic": "PowerShell",
            "observed_change": "Activates local ppe_python environment.",
            "ocr_cmd_or_values": "conda activate ppe_python",
            "is_presenter_local": True,
            "marks": [],
        })
        legacy_raw = json.dumps({
            "kind": "GUI_DEMO",
            "app_or_topic": "PPE",
            "action_title": "Run solver",
            "summary": "Runs solver.",
            "details": "Click Run.",
            "cmd": "python run.py",
        })
        recs = [
            {"source_video": "v1.mp4", "timestamp_sec": 10.0, "image_path": "a.png", **parse_vlm_response(new_raw)},
            {"source_video": "v1.mp4", "timestamp_sec": 20.0, "image_path": "b.png", **parse_vlm_response(term_raw)},
            {"source_video": "v1.mp4", "timestamp_sec": 30.0, "image_path": "c.png", **parse_vlm_response(legacy_raw)},
        ]
        gui_steps, whiteboards = vlm_records_to_events(recs)
        self.assertEqual(len(gui_steps), 3)
        self.assertEqual(len(whiteboards), 0)
        self.assertEqual(gui_steps[0]["kind"], "GUI_INSPECTION")
        self.assertEqual(gui_steps[0]["cmd"], "VoltageSource_acsource")
        self.assertTrue(gui_steps[1]["is_presenter_local"])
        self.assertEqual(gui_steps[2]["action_title"], "Run solver")

    def test_pass0_context_caching_and_chapter_bundling(self) -> None:
        transcripts = [
            {"source_video": "lab1.mp4", "start_sec": 10.0, "end_sec": 20.0, "text": "Waiting for Zoom"},
            {"source_video": "lab1.mp4", "start_sec": 120.0, "end_sec": 140.0, "text": "Inspect resistor_ckt.csv"},
            {"source_video": "lab1.mp4", "start_sec": 320.0, "end_sec": 350.0, "text": "Run simulation"},
        ]
        mock_ctx = {
            "environments": [{"canonical_cmd": "conda activate computational_physics", "variants": [], "note": "Use this env"}],
            "files_and_syntax": [{"name": "resistor_ckt.csv", "role": "read_only_provided", "syntax_rule": "ComponentType_ComponentName", "note": "Do not edit"}],
            "videos": {
                "lab1.mp4": {
                    "chapters": [
                        {"start_sec": 0, "end_sec": 60, "title": "Zoom Lobby", "mode": "presenter_setup", "brief": "Waiting", "skip_vlm": True},
                        {"start_sec": 61, "end_sec": 240, "title": "Inspect resistor_ckt.csv", "mode": "file_inspection", "brief": "Read-only CSV", "skip_vlm": False},
                        {"start_sec": 241, "end_sec": 400, "title": "Run PPE Solver", "mode": "student_workflow", "brief": "Run solver", "skip_vlm": False},
                    ]
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "course_context.json"
            ctx = build_course_context(
                transcripts,
                backend="local_qwen",
                local_runner=lambda _p, _m: json.dumps(mock_ctx),
                cache_path=cache_file,
            )
            self.assertTrue(cache_file.is_file())
            # Cached read does not invoke runner again
            ctx2 = build_course_context(transcripts, backend="none", cache_path=cache_file)
            self.assertEqual(ctx2["files_and_syntax"][0]["name"], "resistor_ckt.csv")

            bundle = build_course_bundle("ComPhys", "comphys", [], transcripts, [], [], course_context=ctx)
            stations = bundle["modules"][0]["stations"]
            self.assertEqual([s["title"] for s in stations], ["Inspect resistor_ckt.csv", "Run PPE Solver"])
            self.assertIn("course_reference", bundle)

    def test_pass2_synthesis_preserves_coordinates_and_exports_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img = tmp / "f1.png"
            cv2.imwrite(str(img), np.zeros((120, 160, 3), dtype=np.uint8))

            gui_steps = [{
                "source_video": "lab1.mp4",
                "timestamp_sec": 100.0,
                "kind": "GUI_INSPECTION",
                "app_name": "Excel",
                "observed_change": "Shows resistor_ckt.csv",
                "instructions": "Shows resistor_ckt.csv",
                "summary": "Shows resistor_ckt.csv",
                "cmd": "conda activate ppe_python",
                "is_presenter_local": True,
                "marks": [{"kind": "box", "label": "Cell A1", "x": 111.0, "y": 222.0, "w": 333.0, "h": 44.0, "role": "v"}],
                "hotspot": {"q": "Click", "target": [111.0, 222.0, 333.0, 44.0], "ok": "ok", "hint": "hint"},
                "image_path": str(img),
            }]
            ctx = {
                "environments": [{"canonical_cmd": "conda activate computational_physics", "variants": [{"cmd": "conda activate ppe_python", "sessions": ["lab1.mp4"], "scope": "presenter_local"}], "note": "Use computational_physics"}],
                "files_and_syntax": [{"name": "resistor_ckt.csv", "role": "read_only_provided", "syntax_rule": "ComponentType_ComponentName", "note": "Provided read-only"}],
                "videos": {"lab1.mp4": {"chapters": [{"start_sec": 0, "end_sec": 200, "title": "Inspecting resistor_ckt.csv", "mode": "file_inspection", "brief": "Read-only CSV", "skip_vlm": False}]}},
            }
            bundle = build_course_bundle("ComPhys", "comphys", [], [{"source_video": "lab1.mp4", "start_sec": 95.0, "end_sec": 110.0, "text": "Provided CSV"}], gui_steps, [], course_context=ctx)

            synth_reply = {
                "stations": {
                    "m0_s0": {
                        "short": "CSV Syntax",
                        "title": "Inspecting pre-made resistor_ckt.csv",
                        "bigidea": "Understand ComponentType_ComponentName in the provided CSV.",
                        "term": "ComponentType_ComponentName",
                        "term_desc": "Read-only cell syntax used inside lecturer-provided circuit CSVs.",
                        "example": "Inspect VoltageSource_acsource in resistor_ckt.csv.",
                        "traps": ["Do not edit resistor_ckt.csv; it is a lecturer-provided input."],
                        "callouts": [
                            {"kind": "read_only", "text": "resistor_ckt.csv is provided by lecturers—inspect only."},
                            {"kind": "env_note", "text": "Lab 1 shows presenter-local ppe_python; students use computational_physics."},
                        ],
                        "events": {
                            "m0_s0_g0": {
                                "action_title": "Inspect VoltageSource_acsource cell",
                                "summary": "Read-only cell syntax.",
                                "details": "Inspect VoltageSource_acsource in Excel.",
                                "cmd": "conda activate computational_physics",
                                "mark_labels": ["Syntax cell"],
                            }
                        },
                    }
                }
            }
            out_bundle = synthesize_bundle(bundle, ctx, backend="local_qwen", local_runner=lambda _p, _m: json.dumps(synth_reply))
            ev = out_bundle["modules"][0]["stations"][0]["gui_steps"][0]
            # Coordinates strictly preserved
            self.assertEqual((ev["marks"][0]["x"], ev["marks"][0]["y"], ev["marks"][0]["w"], ev["marks"][0]["h"]), (111.0, 222.0, 333.0, 44.0))
            self.assertEqual(ev["hotspot"]["target"], [111.0, 222.0, 333.0, 44.0])
            self.assertEqual(ev["marks"][0]["label"], "Syntax cell")

            guide_dir = export_to_metro_guide(out_bundle, tmp / "comphys")
            html_txt = (guide_dir / "content.html").read_text(encoding="utf-8")
            self.assertIn("Files, syntax &amp; environments", html_txt)
            self.assertIn("Read-only input", html_txt)
            self.assertIn("Env note", html_txt)
            self.assertIn("conda activate computational_physics", html_txt)

    def test_task_entry_from_cache_runs_with_none_and_mocked_gemini(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cache = tmp / "_cache"
            cache.mkdir()
            img = cache / "kf1.png"
            cv2.imwrite(str(img), np.zeros((120, 160, 3), dtype=np.uint8))
            (cache / "lab1_transcript.json").write_text(
                json.dumps([{"source_video": "lab1.mp4", "start_sec": 10.0, "end_sec": 20.0, "text": "Inspect CSV"}]),
                encoding="utf-8",
            )
            (cache / "vlm_results.jsonl").write_text(
                json.dumps({
                    "source_video": "lab1.mp4",
                    "timestamp_sec": 12.0,
                    "image_path": str(img),
                    "kind": "GUI_INSPECTION",
                    "app_or_topic": "Excel",
                    "observed_change": "Displays resistor_ckt.csv",
                    "marks": [],
                }) + "\n",
                encoding="utf-8",
            )

            rc_none = task_main([
                "build",
                "--from-cache", str(cache),
                "--out-dir", str(tmp / "out_none"),
                "--title", "ComPhys",
                "--slug", "comphys",
                "--synth-backend", "none",
            ])
            self.assertEqual(rc_none, 0)
            self.assertTrue((tmp / "out_none" / "course_bundle.json").is_file())

            with patch.dict("os.environ", {"GEMINI_API_KEY": "fake-key"}), \
                 patch("course_pipeline.synthesizer._gemini_generate_json", return_value={"environments": [], "files_and_syntax": [], "videos": {}}):
                rc_gem = task_main([
                    "build",
                    "--from-cache", str(cache),
                    "--out-dir", str(tmp / "out_gem"),
                    "--title", "ComPhys",
                    "--slug", "comphys",
                    "--synth-backend", "gemini",
                ])
                self.assertEqual(rc_gem, 0)
                self.assertTrue((tmp / "out_gem" / "comphys" / "guide.json").is_file())

    def test_local_qwen_chunks_pass0_per_video_and_pass2_per_module(self) -> None:
        transcripts = [
            {"source_video": "v1.mp4", "start_sec": 10.0, "end_sec": 20.0, "text": "Use ppe_python"},
            {"source_video": "v2.mp4", "start_sec": 10.0, "end_sec": 20.0, "text": "Use computational_physics"},
        ]
        p0_calls: list[str] = []

        def fake_p0(prompt: str, _max_toks: int) -> str:
            p0_calls.append(prompt)
            if "Reconcile environments" in prompt:
                return json.dumps({
                    "environments": [{"canonical_cmd": "conda activate computational_physics", "variants": [{"cmd": "conda activate ppe_python", "sessions": ["v1.mp4"], "scope": "presenter_local"}], "note": "Use computational_physics"}],
                    "files_and_syntax": [],
                })
            vid = "v1.mp4" if "v1.mp4" in prompt else "v2.mp4"
            return json.dumps({
                "environments": [{"canonical_cmd": "conda activate ppe_python" if vid == "v1.mp4" else "conda activate computational_physics"}],
                "files_and_syntax": [],
                "videos": {vid: {"chapters": [{"start_sec": 0, "end_sec": 60, "title": f"Topic {vid}", "mode": "student_workflow", "brief": "Brief", "skip_vlm": False}]}},
            })

        ctx = build_course_context(transcripts, backend="local_qwen", local_runner=fake_p0)
        self.assertEqual(len(p0_calls), 3)  # v1 + v2 + merge
        self.assertEqual(ctx["environments"][0]["canonical_cmd"], "conda activate computational_physics")

        gui_steps = [
            {"source_video": "v1.mp4", "timestamp_sec": 12.0, "kind": "GUI_ACTION", "app_name": "PPE", "observed_change": "Step 1", "instructions": "Step 1", "summary": "Step 1", "marks": [{"kind": "box", "label": "Btn", "x": 50.0, "y": 60.0, "w": 100.0, "h": 40.0, "role": "c"}], "image_path": ""},
            {"source_video": "v2.mp4", "timestamp_sec": 12.0, "kind": "GUI_ACTION", "app_name": "PPE", "observed_change": "Step 2", "instructions": "Step 2", "summary": "Step 2", "marks": [{"kind": "box", "label": "Run", "x": 70.0, "y": 80.0, "w": 90.0, "h": 30.0, "role": "c"}], "image_path": ""},
        ]
        bundle = build_course_bundle("ComPhys", "comphys", [], transcripts, gui_steps, [], course_context=ctx)
        p2_calls: list[str] = []

        def fake_p2(prompt: str, _max_toks: int) -> str:
            p2_calls.append(prompt)
            sid = "m0_s0" if '"m0_s0"' in prompt else "m1_s0"
            ev_id = f"{sid}_g0"
            return json.dumps({"stations": {sid: {"title": f"Synth {sid}", "events": {ev_id: {"action_title": f"Act {sid}", "mark_labels": [f"Lbl {sid}"]}}}}})

        out = synthesize_bundle(bundle, ctx, backend="local_qwen", local_runner=fake_p2)
        self.assertEqual(len(p2_calls), 2)  # 1 batch per module
        self.assertEqual(out["modules"][0]["stations"][0]["title"], "Synth m0_s0")
        self.assertEqual(out["modules"][1]["stations"][0]["title"], "Synth m1_s0")
        self.assertEqual(out["modules"][0]["stations"][0]["gui_steps"][0]["marks"][0]["x"], 50.0)


if __name__ == "__main__":
    unittest.main()
