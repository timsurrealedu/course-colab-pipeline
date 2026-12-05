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
    _sanitize_cmd,
    build_course_bundle,
    build_transcript_window,
    build_vlm_keyframe_prompt,
    find_chapter_context,
    normalize_marks,
    parse_vlm_response,
    transpose_cached_marks,
    vlm_records_to_events,
)
from course_pipeline.metro_export import (
    _compute_auto_zoom,
    _curate_visual_events,
    _filter_grounded_marks,
    export_to_metro_guide,
)
from course_pipeline.ocr_grounding import frame_matches_ocr, verify_and_snap_marks
from course_pipeline.video_frames import _compute_visual_diff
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
            # Coordinates strictly preserved, and local_qwen keeps original Pass 1 mark label
            self.assertEqual((ev["marks"][0]["x"], ev["marks"][0]["y"], ev["marks"][0]["w"], ev["marks"][0]["h"]), (111.0, 222.0, 333.0, 44.0))
            self.assertEqual(ev["hotspot"]["target"], [111.0, 222.0, 333.0, 44.0])
            self.assertEqual(ev["marks"][0]["label"], "Cell A1")

            with patch.dict("os.environ", {"GEMINI_API_KEY": "fake-key"}), \
                 patch("course_pipeline.synthesizer._gemini_generate_json", return_value=synth_reply):
                out_gem = synthesize_bundle(bundle, ctx, backend="gemini")
                self.assertEqual(out_gem["modules"][0]["stations"][0]["gui_steps"][0]["marks"][0]["label"], "Syntax cell")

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

    def test_xyxy_box_order_and_transpose_cached_marks(self) -> None:
        raw = json.dumps({
            "kind": "TERMINAL",
            "app_or_topic": "Anaconda Prompt",
            "observed_change": "Lists conda environments.",
            "ocr_cmd_or_values": "conda info --env",
            "marks": [
                {"kind": "type", "label": "cmd", "box_2d": [154, 62, 546, 112], "value": "conda info --env"},
                {"kind": "click", "label": "Click terminal", "box_2d": [100, 100, 200, 200]},
            ],
        })
        parsed = parse_vlm_response(raw, box_order="xyxy")
        # TERMINAL drops click marks; type mark has wide w=392, h=50 (not tall w=50, h=392)
        self.assertEqual(len(parsed["marks"]), 1)
        m = parsed["marks"][0]
        self.assertEqual((m["x"], m["y"], m["w"], m["h"]), (154.0, 62.0, 392.0, 50.0))

        # Verify transpose_cached_marks fixes an old yxyx-parsed Qwen3-VL cache record
        old_rec = {
            "kind": "GUI_INSPECTION",
            "marks": [{"kind": "circle", "label": "item", "x": 188.5, "y": 284.5, "r": 48.5}],
            "hotspot": {"q": "Click", "target": [100.0, 200.0, 50.0, 300.0], "ok": "ok", "hint": "h"},
        }
        fixed = transpose_cached_marks(old_rec)
        self.assertEqual(fixed["marks"][0]["x"], 284.5)
        self.assertEqual(fixed["marks"][0]["y"], 188.5)
        self.assertEqual(fixed["marks"][0]["r"], 36.0)
        self.assertEqual(fixed["hotspot"]["target"], [200.0, 100.0, 300.0, 50.0])

    def test_truncated_json_salvage_and_cmd_sanitizer(self) -> None:
        truncated = (
            '```json\n{\n  "kind": "GUI_INSPECTION",\n  "app_or_topic": "File Explorer",\n'
            '  "observed_change": "File Explorer shows requirements.txt.",\n'
            '  "ocr_cmd_or_values": "certifi==2019.6.16\\ncycler==0.10.0\\ndjango==2.2.1'
        )
        parsed = parse_vlm_response(truncated)
        self.assertEqual(parsed["kind"], "GUI_INSPECTION")
        self.assertEqual(parsed["observed_change"], "File Explorer shows requirements.txt.")
        self.assertNotIn("```json", parsed["details"])
        self.assertNotEqual(parsed["summary"], "{")
        self.assertEqual(parsed["cmd"], "")

        self.assertEqual(_sanitize_cmd("certifi==2019.6.16\ncycler==0.10.0", "GUI_INSPECTION"), "")
        self.assertEqual(_sanitize_cmd("a. Open MS Excel\nb. Rules: ComponentType", "SLIDE"), "")
        self.assertEqual(
            _sanitize_cmd("(base) C:\\Users\\GeoAI-4>conda activate ppe_python", "TERMINAL"),
            "conda activate ppe_python",
        )

    def test_metro_export_caps_steps_fixes_word_boundary_and_softer_zoom(self) -> None:
        zoom = _compute_auto_zoom([{"kind": "click", "x": 300.0, "y": 200.0}])
        self.assertIsNotNone(zoom)
        self.assertGreaterEqual(zoom[2], 540)
        self.assertGreaterEqual(zoom[3], 380)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img = tmp / "f.png"
            cv2.imwrite(str(img), np.zeros((120, 160, 3), dtype=np.uint8))
            gui_steps = [
                {
                    "source_video": "lab1.mp4",
                    "timestamp_sec": float(i * 10),
                    "kind": "GUI_ACTION",
                    "app_name": "File Explorer",
                    "observed_change": f"The requirements.txt file is now selected and its contents are displayed in step {i}.",
                    "instructions": f"The requirements.txt file is now selected and its contents are displayed in step {i}.",
                    "summary": f"Step {i}",
                    "marks": [{"kind": "box", "label": "Row", "x": 100.0, "y": 100.0, "w": 200.0, "h": 40.0}] if i % 5 == 0 else [],
                    "image_path": str(img),
                }
                for i in range(40)
            ]
            bundle = build_course_bundle("ComPhys", "comphys", [], [], gui_steps, [])
            guide_dir = export_to_metro_guide(bundle, tmp / "comphys")
            vis_txt = (guide_dir / "visuals.js").read_text(encoding="utf-8")
            spec = json.loads(vis_txt.split("Kit.gui(\"k-1-1\", ", 1)[1].rsplit(");", 1)[0])
            self.assertLessEqual(len(spec["steps"]), 14)
            # No mid-word truncation like "are display"
            for st in spec["steps"]:
                self.assertNotIn("are display\"", st["t"])

    def test_right_edge_zoom_noise_filter_blank_mark_filter_and_pip_diff(self) -> None:
        # 1. Right-edge zoom stays >= 540x380 and inside 0..1000
        z = _compute_auto_zoom([{"kind": "click", "x": 866.5, "y": 486.5}])
        self.assertIsNotNone(z)
        self.assertGreaterEqual(z[2], 540)
        self.assertGreaterEqual(z[3], 380)
        self.assertLessEqual(z[0] + z[2], 1000)
        self.assertLessEqual(z[1] + z[3], 1000)

        # 2. Noise app filter drops AnyDesk / Start Menu / Browser New Tab
        curated = _curate_visual_events([
            ("gui", {"app_name": "AnyDesk", "observed_change": "Remote window", "timestamp_sec": 1.0}),
            ("gui", {"app_name": "Start Menu", "observed_change": "Opened Start Menu", "timestamp_sec": 2.0}),
            ("gui", {"app_name": "Browser New Tab", "observed_change": "Address bar", "timestamp_sec": 3.0}),
            ("gui", {"app_name": "Python Power Electronics", "observed_change": "Clicked Run", "timestamp_sec": 4.0}),
        ])
        self.assertEqual(len(curated), 1)
        self.assertEqual(curated[0][1]["app_name"], "Python Power Electronics")

        # 3. Blank-patch & webcam-PiP mark filter on a textured image
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img = tmp / "ui.png"
            canvas = np.full((360, 640, 3), 255, dtype=np.uint8)
            cv2.putText(canvas, "Simulation Parameters", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
            cv2.rectangle(canvas, (540, 5), (635, 60), (80, 20, 120), -1)  # top-right webcam PiP
            cv2.imwrite(str(img), canvas)

            filtered = _filter_grounded_marks([
                {"kind": "box", "label": "Text", "x": 50.0, "y": 400.0, "w": 300.0, "h": 150.0},
                {"kind": "box", "label": "Blank", "x": 50.0, "y": 50.0, "w": 100.0, "h": 80.0},
                {"kind": "click", "label": "Webcam", "x": 920.0, "y": 80.0},
            ], str(img))
            self.assertEqual([m["label"] for m in filtered], ["Text"])

        # 4. _compute_visual_diff ignores top-right webcam PiP motion
        a = np.zeros((180, 320), dtype=np.float32)
        b = a.copy()
        b[:40, 260:] = 1.0  # top-right corner only
        _, tile_diff = _compute_visual_diff(b, a, np, ignore_pip_corner=True)
        self.assertEqual(tile_diff, 0.0)

    def test_terminal_app_drops_click_chrome_bar_and_distinct_t_d(self) -> None:
        # 1. Anaconda Prompt with kind=GUI_ACTION still drops click marks
        mks = normalize_marks(
            [{"kind": "click", "label": "Click to open resistor.ckt", "x": 162.0, "y": 393.5}],
            frame_kind="GUI_ACTION",
            app_name="Anaconda Prompt",
        )
        self.assertEqual(mks, [])

        # 2. Top-left AnyDesk bar mark (12, 12) is dropped by _filter_grounded_marks
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img = tmp / "ui2.png"
            canvas = np.full((360, 640, 3), 255, dtype=np.uint8)
            cv2.putText(canvas, "AnyDesk", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            cv2.putText(canvas, "Run Simulation", (150, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            cv2.imwrite(str(img), canvas)

            kept = _filter_grounded_marks([
                {"kind": "click", "label": "AnyDesk bar", "x": 12.0, "y": 12.0},
                {"kind": "box", "label": "Run Simulation", "x": 200.0, "y": 480.0, "w": 300.0, "h": 120.0},
            ], str(img))
            self.assertEqual([m["label"] for m in kept], ["Run Simulation"])

            # 3. Exported steps have distinct t and d (never truncated prefix)
            bundle = build_course_bundle("ComPhys", "comphys", [], [], [
                {
                    "source_video": "lab1.mp4",
                    "timestamp_sec": 300.0,
                    "kind": "GUI_ACTION",
                    "app_name": "Anaconda Prompt",
                    "observed_change": "User changed directory to D:\\ and opened 'resistor_ckt.csv' at 1.0s.",
                    "instructions": "User changed directory to D:\\ and opened 'resistor_ckt.csv' at 1.0s.",
                    "summary": "User changed directory to D:\\ and opened 'resistor_ckt.csv' at 1.0s.",
                    "cmd": "cd D:\\",
                    "is_presenter_local": True,
                    "marks": [],
                    "image_path": str(img),
                }
            ], [])
            guide_dir = export_to_metro_guide(bundle, tmp / "out")
            vis_txt = (guide_dir / "visuals.js").read_text(encoding="utf-8")
            spec = json.loads(vis_txt.split("Kit.gui(\"k-1-1\", ", 1)[1].rsplit(");", 1)[0])
            st0 = spec["steps"][0]
            self.assertLessEqual(len(st0["t"]), 52)
            self.assertFalse(st0["d"].startswith(st0["t"].rstrip("…")))
            self.assertTrue(st0["d"].startswith("Lecturer "))

    def test_sanitize_cmd_and_ocr_snapping_and_frame_consistency(self) -> None:
        # 1. Non-terminal values rejected; real terminal cmds kept
        self.assertEqual(_sanitize_cmd("wire", "GUI_ACTION", "Excel"), "")
        self.assertEqual(_sanitize_cmd("1.0", "GUI_ACTION", "Python Power Electronics"), "")
        self.assertEqual(_sanitize_cmd("Save parameters", "GUI_ACTION", "Python Power Electronics"), "")
        self.assertEqual(_sanitize_cmd("Positive polarity: 4K", "GUI_ACTION", "Python Power Electronics"), "")
        self.assertEqual(_sanitize_cmd("python manage.py runserver", "GUI_ACTION", "Python Power Electronics"), "python manage.py runserver")

        # 2. OCR mark-snapping on all 3 misaligned cases + dropping hallucinated marks
        ocr = [
            {"text": "Edit circuit parameters", "x": 160.0, "y": 500.0, "w": 140.0, "h": 40.0, "cx": 230.0, "cy": 520.0},
            {"text": "Edit control", "x": 210.0, "y": 660.0, "w": 90.0, "h": 40.0, "cx": 255.0, "cy": 680.0},
            {"text": "Save parameters", "x": 200.0, "y": 465.0, "w": 110.0, "h": 40.0, "cx": 255.0, "cy": 485.0},
            {"text": "Component name: load", "x": 260.0, "y": 350.0, "w": 160.0, "h": 30.0, "cx": 340.0, "cy": 365.0},
            {"text": "Resistor value:", "x": 160.0, "y": 610.0, "w": 85.0, "h": 26.0, "cx": 202.5, "cy": 623.0},
            {"text": "0.01", "x": 270.0, "y": 608.0, "w": 90.0, "h": 32.0, "cx": 315.0, "cy": 624.0},
            {"text": "Existing parameters", "x": 420.0, "y": 610.0, "w": 140.0, "h": 30.0, "cx": 490.0, "cy": 625.0},
        ]
        snapped = verify_and_snap_marks([
            {"kind": "click", "label": "Edit circuit parameters button", "x": 232.0, "y": 677.0},
            {"kind": "click", "label": "Save parameters button", "x": 419.0, "y": 365.0},
            {"kind": "click", "label": "Resistor value input field", "x": 440.0, "y": 625.0},
            {"kind": "click", "label": "Nonexistent Banana Button", "x": 490.0, "y": 625.0},
        ], None, ocr_lines=ocr)
        self.assertEqual(len(snapped), 3)
        self.assertEqual((snapped[0]["x"], snapped[0]["y"]), (230.0, 520.0))  # snapped to Edit circuit parameters
        self.assertEqual((snapped[1]["x"], snapped[1]["y"]), (255.0, 485.0))  # snapped to Save parameters
        self.assertEqual((snapped[2]["x"], snapped[2]["y"]), (315.0, 624.0))  # snapped to 0.01 input field

        # 3. frame_matches_ocr rejects PowerPoint slide mislabeled as Anaconda Prompt
        with tempfile.TemporaryDirectory() as tmpdir:
            slide_img = Path(tmpdir) / "ppt.png"
            cv2.imwrite(str(slide_img), np.full((180, 320, 3), 245, dtype=np.uint8))
            ppt_ocr = [
                {"text": "AutoSave", "x": 10, "y": 10, "w": 50, "h": 20, "cx": 35, "cy": 20},
                {"text": "Present in Teams", "x": 800, "y": 50, "w": 80, "h": 20, "cx": 840, "cy": 60},
                {"text": "Slide 3 of 11", "x": 20, "y": 950, "w": 70, "h": 20, "cx": 55, "cy": 960},
            ]
            self.assertFalse(frame_matches_ocr({"kind": "TERMINAL", "app_name": "Anaconda Prompt"}, str(slide_img), ocr_lines=ppt_ocr))
            self.assertTrue(frame_matches_ocr({"kind": "SLIDE", "app_name": "PowerPoint"}, str(slide_img), ocr_lines=ppt_ocr))

    def test_strict_f1_snapping_uac_filter_and_timestamped_spoken_pass2(self) -> None:
        # 1. File tab, Plot, Edit circuit parameters (not paragraph!), Resistor value box tighten, unverified dropped
        ocr = [
            {"text": "File", "x": 180.0, "y": 320.0, "w": 32.0, "h": 18.0, "cx": 196.0, "cy": 329.0},
            {"text": "You can upload a circuit parameters spreadsheet to", "x": 340.0, "y": 500.0, "w": 300.0, "h": 24.0, "cx": 490.0, "cy": 512.0},
            {"text": "Edit circuit parameters", "x": 160.0, "y": 500.0, "w": 130.0, "h": 34.0, "cx": 225.0, "cy": 517.0},
            {"text": "Resistor value:", "x": 160.0, "y": 540.0, "w": 90.0, "h": 24.0, "cx": 205.0, "cy": 552.0},
            {"text": "100.0", "x": 360.0, "y": 540.0, "w": 60.0, "h": 28.0, "cx": 390.0, "cy": 554.0},
            {"text": "Plot", "x": 175.0, "y": 500.0, "w": 64.0, "h": 32.0, "cx": 207.0, "cy": 516.0},
        ]
        snapped = verify_and_snap_marks([
            {"kind": "click", "label": "Click File tab", "x": 120.0, "y": 290.0},
            {"kind": "click", "label": "Edit circuit parameters button", "x": 360.0, "y": 512.0},
            {"kind": "box", "label": "Resistor value input field", "x": 140.0, "y": 530.0, "w": 300.0, "h": 50.0},
            {"kind": "click", "label": "Click the 'Plot' button for the Current plot", "x": 220.0, "y": 380.0},
            {"kind": "click", "label": "Click 'Yes' to allow changes", "x": 220.0, "y": 380.0},  # no 'Yes' in OCR -> DROPPED
        ], None, ocr_lines=ocr)
        self.assertEqual([m["label"] for m in snapped], [
            "Click File tab",
            "Edit circuit parameters button",
            "Resistor value input field",
            "Click the 'Plot' button for the Current plot",
        ])
        self.assertEqual((snapped[0]["x"], snapped[0]["y"]), (196.0, 329.0))
        self.assertEqual((snapped[1]["x"], snapped[1]["y"]), (225.0, 517.0))
        # Box tightened onto 100.0 (not 300-wide sloppy box)
        self.assertLess(snapped[2]["w"], 120.0)
        self.assertEqual((snapped[3]["x"], snapped[3]["y"]), (207.0, 516.0))

        # 2. Windows Command Processor UAC dropped by _curate_visual_events
        cur = _curate_visual_events([
            ("gui", {"app_name": "Windows Command Processor", "observed_change": "Allow this app to make changes", "timestamp_sec": 10.0}),
            ("gui", {"app_name": "Python Power Electronics", "observed_change": "Shows simulation form", "timestamp_sec": 20.0}),
        ])
        self.assertEqual([c[1]["app_name"] for c in cur], ["Python Power Electronics"])

        # 3. parse_vlm_response preserves lecturer_explanation & Pass 2 receives per-event spoken
        p = parse_vlm_response(json.dumps({
            "kind": "GUI_ACTION",
            "app_or_topic": "PPE",
            "observed_change": "Time duration set to 1.0.",
            "lecturer_explanation": "1.0s captures 60 full cycles at 60 Hz.",
            "marks": [],
        }))
        self.assertEqual(p["lecturer_explanation"], "1.0s captures 60 full cycles at 60 Hz.")

        segs = [{"source_video": "v1.mp4", "start_sec": 518.0, "end_sec": 525.0, "text": "60 cycles at 60 Hz"}]
        bundle = build_course_bundle("C", "c", [], segs, [{
            "source_video": "v1.mp4", "timestamp_sec": 520.0, "kind": "GUI_ACTION",
            "app_name": "PPE", "observed_change": "Set 1.0", "instructions": "Set 1.0", "summary": "Set 1.0", "marks": [],
        }], [])
        seen_prompts: list[str] = []
        synthesize_bundle(bundle, backend="local_qwen", local_runner=lambda pr, _m: (seen_prompts.append(pr) or "{}"))
        self.assertIn("60 cycles at 60 Hz", seen_prompts[0])


if __name__ == "__main__":
    unittest.main()
