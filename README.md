# Course Colab Pipeline → MetroStudyGuide

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timsurrealedu/course-colab-pipeline/blob/main/colab/process_course_folder.ipynb)

Automated batch ingestion of an entire Google Drive course folder (`.pptx` slides + 2+ hour Zoom `.mp4` lecture recordings) into:
1. **Extracted Knowledge Bundle (`course_bundle.json`)**: slide text + speaker notes + rendered slide PNGs, verbatim timestamped speech (`faster-whisper`), deduplicated GUI/whiteboard/annotation keyframes (global + 6×8 local-patch frame diffing), and `Qwen2.5-VL` before/after visual transcriptions of GUI interactions and whiteboard drawings.
2. **MetroStudyGuide v2 Walkthrough Folder**: directly exports multi-module timelines into `Projects/Apps/metrostudyguide/guides/<course-slug>/` with **grounded `Kit.gui` / `Kit.board` `0..1000` overlays**, WebP screenshots (`<= 1280px`), copyable commands, and domain micro-checks, then builds a single offline HTML study guide via `tools/check.py`, `tools/audit_marks.py`, and `tools/build.py`.
3. **Interactive SQLite FTS5 Q&A Index (`course_kb.sqlite`)**: query verbatim quotes, GUI button steps, whiteboard equations, or slide references locally without needing NotebookLM.

## Drive Sync Automation (`sem3/uas` layout)
Pull course videos from Google Drive into `<dest_root>/<course>/classvids` (plus `labvids/` for `comphys` and `netpentest`) using `configs/sem3_uas.json`:
```bash
# Sync directly inside Google Drive (MyDrive/sem3/uas/...) via server-side copy + upload:
PYTHONPATH=src python3 -m course_pipeline.drive_sync --manifest configs/sem3_uas.json --dest drive

# Or sync to local disk:
PYTHONPATH=src python3 -m course_pipeline.drive_sync --manifest configs/sem3_uas.json --dest local
```
- Link-shared folders (e.g. `comphys/labvids`) sync automatically via `gdown` (skipping existing files).
- Private Drive root folders and Drive-to-Drive sync use Google Drive API v3 (`~/.config/course-colab-pipeline/gdrive_token.json` / `client_secrets.json`, or Colab auth).

## Headless Colab GPU Runner (No Browser Needed Once Authed)
1. One-time auth setup on your machine:
   - Colab CLI (`google-colab-cli`): `colab whoami` (caches refresh token in keyring).
   - Google Drive API (for reading/writing private Drive folders headlessly): place OAuth `client_secrets.json` at `~/.config/course-colab-pipeline/client_secrets.json` and run `PYTHONPATH=src python3 -m course_pipeline.drive_sync --manifest configs/sem3_uas.json --dest drive --dry-run` once to cache `gdrive_token.json`.
2. Trigger a full Colab L4 GPU run headlessly (e.g., from task mode):
   ```bash
   PYTHONPATH=src python3 -m course_pipeline.colab_runner \
     --drive-url https://drive.google.com/drive/folders/1qpfoBVcYqWyrfX0HSCC27mf1gkK_Fkoh \
     --title "Computational Physics Lab" --slug comphys-lab --gpu L4
   ```

## Usage
1. Put your course `.pptx` files and downloaded Zoom `.mp4` recordings in one Google Drive folder, e.g. `MyDrive/Courses/COMP6047/`.
2. Open [`colab/process_course_folder.ipynb`](https://colab.research.google.com/github/timsurrealedu/course-colab-pipeline/blob/main/colab/process_course_folder.ipynb) on **Colab Pro (L4 or A100)**, set `COURSE_DIR`, `COURSE_TITLE`, and `COURSE_SLUG`, and run all cells (the notebook clones this repo automatically and checkpoints progress to Drive `_metro_export/_cache/`).
3. Copy or sync the exported `guides/<course-slug>/` bundle into `Projects/Apps/metrostudyguide/guides/` and run:
   ```bash
   python3 ../Apps/metrostudyguide/tools/check.py ../Apps/metrostudyguide/guides/<course-slug>
   python3 ../Apps/metrostudyguide/tools/audit_marks.py ../Apps/metrostudyguide/guides/<course-slug> --out /tmp/audit_marks
   python3 ../Apps/metrostudyguide/tools/build.py ../Apps/metrostudyguide/guides/<course-slug>
   ```
4. Query verbatim quotes or GUI actions locally:
   ```bash
   python3 -m course_pipeline.qa_index --db path/to/course_kb.sqlite --query "button press export"
   ```

## Local Tests
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"
```
