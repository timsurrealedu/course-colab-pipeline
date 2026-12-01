# Course Colab Pipeline — Project Walkthrough

Automated batch ingestion of an entire Google Drive course folder (`.pptx` slide decks + downloaded Zoom `.mp4` lecture recordings) into a searchable SQLite Q&A index and an offline `MetroStudyGuide` v2.0 interactive study guide.

## What Was Built

- **PPTX Slide & Visual Extractor (`src/course_pipeline/pptx_extract.py`):**
  - `extract_pptx_text` extracts slide titles, body text, and speaker notes via `python-pptx` (with a pure-stdlib OOXML XML fallback when `python-pptx` is absent).
  - `render_pptx_to_pngs` converts `.pptx` decks to per-slide PNGs via LibreOffice + `pdftoppm` on Colab/Linux so embedded charts and diagrams are preserved.
- **Video Keyframe Deduplicator (`src/course_pipeline/video_frames.py`):**
  - `extract_unique_keyframes` samples lecture `.mp4` files with OpenCV (`cv2`), normalizes grayscale thumbnails, and keeps only frames whose visual difference exceeds `diff_threshold` (spaced by `min_gap_sec`), isolating GUI menu/button transitions and whiteboard drawing updates with timestamps.
- **Colab Pro Batch Multimodal Pipeline (`colab/process_course_folder.ipynb`):**
  - Mounts Google Drive and ingests every `.pptx` and `.mp4` in `COURSE_DIR` at once (no manual file-by-file picking).
  - Transcribes verbatim speech with timestamps via `faster-whisper` (`large-v3`), extracts unique keyframes, and runs `Qwen/Qwen2.5-VL-7B-Instruct` on Colab Pro (L4/A100) to produce structured `GUI_DEMO` walkthroughs and `WHITEBOARD` LaTeX/diagram transcriptions.
- **MetroStudyGuide Exporter & SQLite FTS5 Q&A (`src/course_pipeline/metro_export.py`, `src/course_pipeline/qa_index.py`):**
  - `export_to_metro_guide` generates `guide.json` (`"v2": true`), `content.html`, `quiz.json`, `flash.json`, `visuals.js`, `style.css`, and copies captured slide/GUI/whiteboard PNGs into `assets/` for inlining.
  - `build_course_index` and `query_course_index` index all slides, verbatim transcript segments, GUI walkthroughs, and whiteboard notes into `course_kb.sqlite` (SQLite FTS5) for fast local search.

## How to Run

### 1. Colab Pro Course Processing
1. Put all `.pptx` decks and downloaded Zoom `.mp4` recordings for one course into a single Google Drive folder (e.g., `/content/drive/MyDrive/Courses/MyCourse`).
2. Upload/sync `src/course_pipeline` and open `colab/process_course_folder.ipynb` on Google Colab Pro (L4 24 GB or A100), set `COURSE_DIR`, `COURSE_TITLE`, and `COURSE_SLUG`, and run all cells.
3. Copy the exported `_metro_export/<COURSE_SLUG>/` folder into `Projects/Apps/metrostudyguide/guides/` and build the single-file offline HTML:
   ```bash
   python3 ../../Apps/metrostudyguide/tools/check.py ../../Apps/metrostudyguide/guides/<course-slug>
   python3 ../../Apps/metrostudyguide/tools/build.py ../../Apps/metrostudyguide/guides/<course-slug>
   ```

### 2. Local Tests & FTS5 Q&A Query
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m course_pipeline.qa_index --db path/to/course_kb.sqlite --query "Export"
```

## Verification Results
- Ran `PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v` (`tests/test_course_pipeline.py`): **1/1 end-to-end test passed**, verifying synthetic `.pptx` extraction, synthetic `cv2` `.mp4` keyframe extraction (2 scenes detected), SQLite FTS5 querying, `MetroStudyGuide` export with `assets/gui-001.png`, `metrostudyguide/tools/check.py` (exit 0, **0 errors, 0 warnings**), and `metrostudyguide/tools/build.py` producing `out/ds-demo-2026.html`.
- Validated `colab/process_course_folder.ipynb` as valid `nbformat == 4` JSON.
- *Pending runtime verification:* Running `faster-whisper` + `Qwen2.5-VL-7B-Instruct` on real course `.mp4`/`.pptx` files inside Google Colab Pro.
