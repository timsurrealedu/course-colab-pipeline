# Course Colab Pipeline → MetroStudyGuide

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timsurrealedu/course-colab-pipeline/blob/main/colab/process_course_folder.ipynb)

Automated batch ingestion of an entire Google Drive course folder (`.pptx` slides + 2+ hour Zoom `.mp4` lecture recordings) into:
1. **Extracted Knowledge Bundle (`course_bundle.json`)**: slide text + speaker notes + rendered slide PNGs, verbatim timestamped speech (`faster-whisper`), deduplicated GUI/whiteboard/annotation keyframes (global + 6×8 local-patch frame diffing), and `Qwen2.5-VL` before/after visual transcriptions of GUI interactions and whiteboard drawings.
2. **MetroStudyGuide v2 Folder**: directly exports multi-module timelines into `Projects/Apps/metrostudyguide/guides/<course-slug>/` (with real GUI/whiteboard `assets/` inlined) and builds a single offline HTML study guide via `tools/check.py` + `tools/build.py`.
3. **Interactive SQLite FTS5 Q&A Index (`course_kb.sqlite`)**: query verbatim quotes, GUI button steps, whiteboard equations, or slide references locally without needing NotebookLM.

## Drive Sync Automation (`sem3/uas` layout)
Pull course videos from Google Drive into `<dest_root>/<course>/classvids` (plus `labvids/` for `comphys` and `netpentest`) using `configs/sem3_uas.json`:
```bash
PYTHONPATH=src python3 -m course_pipeline.drive_sync --manifest configs/sem3_uas.json
```
- Link-shared folders (e.g. `comphys/labvids`) sync automatically via `gdown` (skipping existing files).
- Private Drive root folders with subfolders sync via Google Drive API v3 (OAuth `client_secrets.json` / Colab auth) or `--rclone-remote <remote>`.

## Usage
1. Put your course `.pptx` files and downloaded Zoom `.mp4` recordings in one Google Drive folder, e.g. `MyDrive/Courses/COMP6047/`.
2. Open [`colab/process_course_folder.ipynb`](https://colab.research.google.com/github/timsurrealedu/course-colab-pipeline/blob/main/colab/process_course_folder.ipynb) on **Colab Pro (L4 or A100)**, set `COURSE_DIR`, `COURSE_TITLE`, and `COURSE_SLUG`, and run all cells (the notebook clones this repo automatically and checkpoints progress to Drive `_metro_export/_cache/`).
3. Copy or sync the exported `guides/<course-slug>/` bundle into `Projects/Apps/metrostudyguide/guides/` and run:
   ```bash
   python3 ../Apps/metrostudyguide/tools/check.py ../Apps/metrostudyguide/guides/<course-slug>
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
