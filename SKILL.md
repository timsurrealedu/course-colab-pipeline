---
name: course-colab-pipeline
description: Extract Google Drive course folders (.pptx slides + 2+ hour .mp4 lecture/lab videos) into grounded MetroStudyGuide v2.1 Kit.gui / Kit.board walkthroughs, SQLite FTS5 Q&A indexes, and offline HTML study guides using Colab Qwen2.5-VL, Gemini 2.5 Flash, or Gemini App Tasks Mobile. Use when running or updating the course ingestion pipeline, Colab notebook, Drive sync, or multimodal keyframe extraction.
---

# Course Colab Pipeline

Repo: `https://github.com/timsurrealedu/course-colab-pipeline.git` (local: `/home/timsurreal/Documents/Workspace/Projects/Automation/course-colab-pipeline`)

## Gemini App Tasks (Mobile & Web) Workflow

In a Gemini App Tasks cloud container (`/working_dir/<conv_id>/`):

```bash
git clone --depth 1 https://github.com/timsurrealedu/course-colab-pipeline.git /working_dir/<conv_id>/pipeline
git clone --depth 1 https://github.com/timsurrealedu/metro-study-guide.git /working_dir/<conv_id>/metro
export PYTHONPATH=/working_dir/<conv_id>/pipeline/src
```

Choose the fastest mode for the user's files:

1. **Mode 1 — Existing Drive `_metro_export` (fastest on mobile, 0 GPU)**:
   - Read `<course>/_metro_export/course_bundle.json`, `course_kb.sqlite`, and WebPs/keyframes via Drive connector.
   - Inspect/refine `marks` (`0..1000` `[ymin, xmin, ymax, xmax]`), `cmd`, `trap`, `hotspot`, and domain `check` using Gemini's native vision, then build:
     ```bash
     python3 -m course_pipeline.task_entry build \
       --from-bundle <course_bundle.json> \
       --out-dir /working_dir/<conv_id>/work \
       --title "<TITLE>" --slug "<SLUG>" \
       --metro-dir /working_dir/<conv_id>/metro \
       --html-out /working_dir/<conv_id>/artifacts/file_generation/ttl=63d/output/<SLUG>.html
     ```
   - Deliver via `google:show_file`.

2. **Mode 2 — Direct Native-Vision Extraction (slides + videos <= 150 MB, 0 GPU)**:
   - Run `task_entry extract` (uses `cv2` if present, or `ffmpeg` scene-change fallback automatically):
     ```bash
     python3 -m course_pipeline.task_entry extract \
       --input-dir <INPUT_DIR> --out-dir /working_dir/<conv_id>/work
     ```
   - Inspect the keyframes in `task_manifest.json` with Gemini's native vision and write `vlm_results.jsonl` with grounded `0..1000` `marks`, `action_title`, `cmd`, `trap`, `hotspot`, and domain `check` (no meta-filler).
   - Build & deliver:
     ```bash
     python3 -m course_pipeline.task_entry build \
       --from-annotations /working_dir/<conv_id>/work/vlm_results.jsonl \
       --manifest /working_dir/<conv_id>/work/task_manifest.json \
       --out-dir /working_dir/<conv_id>/work \
       --title "<TITLE>" --slug "<SLUG>" \
       --metro-dir /working_dir/<conv_id>/metro \
       --html-out /working_dir/<conv_id>/artifacts/file_generation/ttl=63d/output/<SLUG>.html
     ```
   - Deliver via `google:show_file`.

3. **Mode 3 — Huge 2+ Hour Multi-GB `.mp4` Course Folder or Pulling a Shared Link into Drive (Colab GPU)**:
   - Gemini App Tasks Mobile containers have no GPU or local Colab OAuth keyring. When `recommended_mode == "colab"`, or when the user gives a Google Drive link to pull into `MyDrive/UNI/BINUS/SEM3/UAS/<course>/<stream>`, run:
     ```bash
     python3 -m course_pipeline.task_entry colab-link \
       --course "<comphys|comptech|netpentest|ai|ada|agama>" \
       --stream "<classvids|labvids|root>" \
       --source-link "<OPTIONAL_DRIVE_URL>" \
       --title "<TITLE>" --slug "<SLUG>"
     ```
   - Give the user the 1-tap Colab URL + Cell 2 form values (`DRIVE_BASE`, `COURSE`, `STREAM_KIND`, `SOURCE_LINK`, `COURSE_TITLE`, `COURSE_SLUG`, `SCAN_STREAM_ONLY`). Running Colab once pulls the link straight into their structured Drive folder, extracts everything, and saves `_metro_export/<SLUG>.html`; Mode 1 can then polish/deliver it on mobile.

## Local CLI / Headless GPU Runner

```bash
# Headless Colab L4/A100/T4 run
PYTHONPATH=src python3 -m course_pipeline.colab_runner \
  --drive-url "<DRIVE_FOLDER_URL>" --title "<TITLE>" --slug "<SLUG>" --gpu auto

# Local Gemini 2.5 Flash run
PYTHONPATH=src python3 -m course_pipeline.gemini_pipeline \
  --course-dir "<DIR>" --out-dir "<OUT>" --title "<TITLE>" --slug "<SLUG>"

# Unit tests (includes metrostudyguide check.py, audit_marks.py, build.py)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## QA Gate

`task_entry build --metro-dir ...` automatically runs `check.py` (0 errors/warnings, `[12, 988]` edge-clip guard), `audit_marks.py` (close-up crops + pixel-std blank-box check), and `build.py` (single offline HTML).
