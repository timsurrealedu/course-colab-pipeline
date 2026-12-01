"""Unit tests for Google Drive course folder mapping and manifest sync."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from course_pipeline.drive_sync import (
    classify_stream_kind,
    ensure_course_tree,
    ensure_google_drive_course_tree,
    extract_folder_id,
    normalize_course_name,
    sync_from_manifest,
    sync_manifest_to_google_drive,
)


class TestDriveSync(unittest.TestCase):
    def test_extract_folder_id_handles_u0_and_plain_urls(self) -> None:
        self.assertEqual(
            extract_folder_id("https://drive.google.com/drive/u/0/folders/1l9jwZTGKpwZ2ZNEP9R19hUpnYcNABaF7"),
            "1l9jwZTGKpwZ2ZNEP9R19hUpnYcNABaF7",
        )
        self.assertEqual(
            extract_folder_id("https://drive.google.com/drive/folders/1qpfoBVcYqWyrfX0HSCC27mf1gkK_Fkoh?usp=sharing"),
            "1qpfoBVcYqWyrfX0HSCC27mf1gkK_Fkoh",
        )

    def test_course_normalization_and_tree_layout(self) -> None:
        self.assertEqual(normalize_course_name("Compilation Techniques"), "comptech")
        self.assertEqual(normalize_course_name("SCIE6063 - Computational Physics"), "comphys")
        self.assertEqual(normalize_course_name("Network Penetration Testing"), "netpentest")
        self.assertEqual(classify_stream_kind("Lab Videos", "comphys"), "labvids")
        self.assertEqual(classify_stream_kind("Lab Videos", "comptech"), "classvids")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "sem3" / "uas"
            tree = ensure_course_tree(root, ["comptech", "comphys", "netpentest", "ai"])
            self.assertTrue((root / "comptech" / "classvids").is_dir())
            self.assertFalse((root / "comptech" / "labvids").exists())
            self.assertTrue((root / "comphys" / "classvids").is_dir())
            self.assertTrue((root / "comphys" / "labvids").is_dir())
            self.assertTrue((root / "netpentest" / "classvids").is_dir())
            self.assertTrue((root / "netpentest" / "labvids").is_dir())
            self.assertTrue((root / "ai" / "classvids").is_dir())
            self.assertIn("labvids", tree["comphys"])

    def test_sync_from_manifest_uses_public_sync_and_graceful_auth_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dest_root = tmp / "sem3" / "uas"
            manifest = tmp / "manifest.json"
            manifest.write_text(
                json.dumps({
                    "dest_root": str(dest_root),
                    "courses": ["comptech", "comphys", "netpentest"],
                    "lab_courses": ["comphys", "netpentest"],
                    "root_folder": "https://drive.google.com/drive/u/0/folders/1l9jwZTGKpwZ2ZNEP9R19hUpnYcNABaF7",
                    "explicit_folders": [
                        {
                            "course": "comphys",
                            "kind": "labvids",
                            "url": "https://drive.google.com/drive/folders/1qpfoBVcYqWyrfX0HSCC27mf1gkK_Fkoh",
                        }
                    ],
                }),
                encoding="utf-8",
            )
            with patch("course_pipeline.drive_sync.sync_public_folder", return_value={"discovered": 2, "downloaded": ["a.mp4"], "skipped": []}) as mock_pub, \
                 patch("course_pipeline.drive_sync.sync_private_drive_root", side_effect=RuntimeError("missing auth")):
                report = sync_from_manifest(manifest)

            mock_pub.assert_called_once()
            self.assertEqual(report["explicit_results"][0]["course"], "comphys")
            self.assertEqual(report["explicit_results"][0]["kind"], "labvids")
            self.assertEqual(report["root_result"]["status"], "auth_required")
            self.assertTrue((dest_root / "comphys" / "labvids").is_dir())
            self.assertTrue((dest_root / "comptech" / "classvids").is_dir())

    def test_sync_manifest_to_google_drive_creates_sem3_uas_tree_and_copies(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = Path(tmpdir) / "manifest.json"
            manifest.write_text(
                json.dumps({
                    "drive_dest_parts": ["sem3", "uas"],
                    "courses": ["comptech", "comphys", "netpentest"],
                    "lab_courses": ["comphys", "netpentest"],
                    "root_folder": "https://drive.google.com/drive/u/0/folders/1l9jwZTGKpwZ2ZNEP9R19hUpnYcNABaF7",
                    "explicit_folders": [
                        {
                            "course": "comphys",
                            "kind": "labvids",
                            "url": "https://drive.google.com/drive/folders/1qpfoBVcYqWyrfX0HSCC27mf1gkK_Fkoh",
                        }
                    ],
                }),
                encoding="utf-8",
            )
            fake_tree = {
                "comphys": {"classvids": "id_cp_cls", "labvids": "id_cp_lab"},
                "comptech": {"classvids": "id_ct_cls"},
                "netpentest": {"classvids": "id_np_cls", "labvids": "id_np_lab"},
            }
            with patch("course_pipeline.drive_sync._build_drive_service", return_value=object()), \
                 patch("course_pipeline.drive_sync.ensure_google_drive_course_tree", return_value=fake_tree) as mock_tree, \
                 patch("course_pipeline.drive_sync._upload_public_folder_to_drive", return_value={"copied": ["s1.mp4"], "skipped": []}) as mock_pub, \
                 patch("course_pipeline.drive_sync._drive_list_children", return_value=[{"id": "f1", "name": "Compilation Techniques", "mimeType": "application/vnd.google-apps.folder"}]), \
                 patch("course_pipeline.drive_sync._copy_drive_tree_server_side", return_value={"copied": ["lec1.mp4"], "skipped": []}) as mock_copy:
                res = sync_manifest_to_google_drive(manifest)

            mock_tree.assert_called_once()
            mock_pub.assert_called_once()
            mock_copy.assert_called_once_with(mock_copy.call_args[0][0], "f1", "id_ct_cls", dry_run=False)
            self.assertEqual(res["drive_dest"], "sem3/uas")
            self.assertEqual(res["explicit_results"][0]["copied"], ["s1.mp4"])
            self.assertEqual(res["root_results"][0]["course"], "comptech")
            self.assertEqual(res["root_results"][0]["kind"], "classvids")


if __name__ == "__main__":
    unittest.main()
