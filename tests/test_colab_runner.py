"""Unit tests for headless Colab runner script generation and auth checking."""
from __future__ import annotations

import ast
import subprocess
import unittest
from unittest.mock import patch

from course_pipeline.colab_runner import check_colab_auth, render_colab_job_script


class TestColabRunner(unittest.TestCase):
    def test_render_colab_job_script_is_valid_python(self) -> None:
        src = render_colab_job_script(
            course_title="Computational Physics Lab",
            course_slug="comphys-lab",
            drive_folder_url="https://drive.google.com/drive/folders/1qpfoBVcYqWyrfX0HSCC27mf1gkK_Fkoh",
            drive_output_folder_id="1abcXYZ",
            skip_drive_upload=True,
        )
        ast.parse(src)
        self.assertIn("1qpfoBVcYqWyrfX0HSCC27mf1gkK_Fkoh", src)
        self.assertIn("Qwen/Qwen3-VL-8B-Instruct", src)
        self.assertIn("AutoModelForImageTextToText", src)
        self.assertIn("build_transcript_window", src)
        self.assertIn("build_course_context", src)
        self.assertIn("synthesize_bundle", src)
        self.assertIn("build_vlm_keyframe_prompt", src)
        self.assertIn("marks_count", src)
        self.assertIn("COLAB_DONE", src)

    def test_check_colab_auth_fails_cleanly_when_unauthenticated(self) -> None:
        fake_proc = subprocess.CompletedProcess(
            args=["colab", "sessions"],
            returncode=1,
            stdout="To authorize colab-cli, visit this URL in any browser",
            stderr="",
        )
        with patch("course_pipeline.colab_runner.shutil.which", return_value="/home/timsurreal/.local/bin/colab"), \
             patch("course_pipeline.colab_runner.subprocess.run", return_value=fake_proc):
            ok, msg = check_colab_auth()
        self.assertFalse(ok)
        self.assertIn("not authenticated", msg)


if __name__ == "__main__":
    unittest.main()
