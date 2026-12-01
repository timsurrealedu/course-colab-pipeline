# Course Colab Pipeline → MetroStudyGuide

Automated batch ingestion of an entire Google Drive course folder (`.pptx` slides + downloaded Zoom `.mp4` lecture recordings) into:
1. **Extracted Knowledge Bundle**: slide text + speaker notes + rendered slide PNGs, verbatim timestamped speech (`faster-whisper`), deduplicated GUI/whiteboard keyframes (SSIM/frame-diff), and `Qwen2.5-VL` / `Qwen3-VL` visual transcriptions of GUI steps and whiteboard drawings.
2. **MetroStudyGuide v2 Folder**: directly exports into `Projects/Apps/metrostudyguide/guides/<course-slug>/` (with real GUI/whiteboard `assets/` inlined) and builds a single offline HTML study guide via `tools/check.py` + `tools/build.py`.
3. **Interactive SQLite FTS5 Q&A Index (`course_kb.sqlite`)**: query verbatim quotes, GUI button steps, or slide references locally without needing NotebookLM.

## Usage
1. Put your course `.pptx` files and downloaded Zoom `.mp4` recordings in one Google Drive folder, e.g. `MyDrive/Courses/COMP6047/`.
2. Open `colab/process_course_folder.ipynb` on **Colab Pro (L4 or A100)** (or run via `google-colab-cli`), set `COURSE_DIR` and `COURSE_SLUG`, and execute all cells.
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
