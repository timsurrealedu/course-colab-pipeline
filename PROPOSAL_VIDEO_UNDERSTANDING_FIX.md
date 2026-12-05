# Proposal: Transcript-First 3-Pass Video Understanding & Cross-Session Reconciliation

## 1. Observed Problems & Codebase Root Causes

From reviewing the generated **Computational Physics Lab** Metro study guide and auditing `colab/process_course_folder.ipynb`, `src/course_pipeline/bundle_builder.py`, `src/course_pipeline/colab_runner.py`, `src/course_pipeline/gemini_pipeline.py`, and `src/course_pipeline/metro_export.py`:

### A. Imperative Hallucination on Pre-Made Lecturer Files
- **Symptom:** In the *Inspecting `resistor_ckt.csv`* walkthrough, the guide says:
  > *"Every component uses `ComponentType_ComponentName`. Put `VoltageSource_acsource` and `Resistor_feeder` on the left branch."*
- **Reality:** The `.csv` files are provided read-only by the lecturers—students are **not** supposed to create or edit them. `ComponentType_ComponentName` is the PPE simulator's (`ppe_webapp_py3_4_3_0`) cell syntax inside those pre-made CSVs.
- **Root Cause:** `build_vlm_keyframe_prompt()` (`src/course_pipeline/bundle_builder.py:221-226`) forces a small VLM to act as both **visual grounder** and **instructional designer** on every frame, explicitly demanding `"action_title": "<3-7 word imperative step title>"`, `"details"`, `"trap"`, and `"check"`. When it sees Excel open with `resistor_ckt.csv`, it fabricates an imperative editing step.

### B. Cross-Session Command & Environment Discrepancies
- **Symptom:** An earlier walkthrough instructs `$ conda activate ppe_python` (from a recording on `C:\Users\GeoAI-4>` inside `D:\Fabian\Computational Physics\...`), while a later class session uses `conda activate computational_physics`.
- **Root Cause:**
  1. Keyframes are analyzed in isolation, so presenter-local paths/environments are presented as universal student commands.
  2. There is no whole-course reconciliation pass to detect canonical vs. recording-local environments, commands, or file conventions across sessions.

### C. Tunnel-Vision Video Context & Truncation Bug
- **Current flow:**
  1. `faster-whisper` (`large-v3`) already transcribes the **full audio** of every `.mp4` in Cell 4 *before* the VLM runs.
  2. Yet Cell 5 runs the VLM **blind**, passing only `prev_frame + curr_frame` and `abs(s['start_sec'] - kf.timestamp_sec) <= 20`.
- **Hidden truncation bug (`bundle_builder.py:234`):** `build_vlm_keyframe_prompt()` slices `nearby_text[:800]` from the start. Simply widening the window to `±60s` (~1,800 chars of speech) without fixing that slice would **keep only `t-60s..t-30s` and drop everything spoken AT and AFTER the keyframe**. Also, checking `abs(start_sec - t)` misses long utterances that overlap `t`.

### D. Dumb 20-Minute Slicing & Index-`[0]` Title Bias
- **Root Cause (`bundle_builder.py:327-399`):** `_chunk_video_events()` slices every video into arbitrary `target_window_sec = 1200.0` (20-minute) buckets and derives the **entire station's** `title`, `bigidea`, `term`, `term_desc`, and `example` from **`b["gui_steps"][0]` (or `b["whiteboards"][0]`) only**.
- Even with perfect VLM outputs, if minute `00:15` of a 20-minute bucket is opening `resistor_ckt.csv` to explain its syntax and minutes `02:00-19:00` are running the simulation, the entire station gets titled and summarized after frame `[0]`.

### E. 3× Duplicated VLM Loops & Hardcoded Model Class
- The `±20s` filter and VLM loop are duplicated across `colab/process_course_folder.ipynb`, `src/course_pipeline/colab_runner.py`, and `src/course_pipeline/gemini_pipeline.py`.
- `process_course_folder.ipynb` and `colab_runner.py` hardcode `Qwen2_5_VLForConditionalGeneration`, blocking clean drop-in upgrades to newer VLMs (`Qwen3-VL-8B-Instruct`).

### F. Session Provenance in Batched Topics *(Already Fixed)*
- Stations now carry `source_video` and `session_label`, rendered across `data-tag`, `Session video:`, Go deeper headers, cheat sheet, flashcards, and `quiz.json` (`16/16` tests passing).

---

## 2. Why Swapping to a Bigger VLM (`Qwen/Qwen4-35B-A3B`) Is Not the Fix

`Qwen/Qwen4-35B-A3B` (35B MoE + ~20B N-gram/Engram table + 2B MTP) is impractical as a Colab default (~113–115 GB BF16, ~75 GB FP8; OOMs on T4 16GB; tight/brittle on L4 24GB even in 4-bit with CPU offloading; only comfortable on A100 40/80GB).

More importantly, **a 35B or 100B VLM running isolated per-keyframe prompts still cannot know cross-session drift or whole-lecture intent**, and a post-hoc text-only patch **cannot fix hallucinated `0..1000` `marks` or `hotspot` questions already baked into `vlm_results.jsonl`**.

---

## 3. Proposed Architecture: Transcript-First 3-Pass Pipeline

Because full transcripts for **all** videos already exist before VLM inference starts, invert the pipeline from **VLM-first + post-patch** to **Transcript-First (Pass 0 → Pass 1 → Pass 2)**.

```text
Cell 4: Whisper (all videos) + Keyframes
   │
   ▼
Pass 0 (Text-only, BEFORE VLM): Whole-Course Transcript Brief & Semantic Chapters
   ├── course_context.json:
   │     • Semantic chapter boundaries + mode per video
   │     • File/Syntax/Env registry (read-only vs student-edited, canonical vs local envs)
   │     • Low-value / off-topic windows (Zoom waiting, lecturer local debugging)
   │
   ▼
Pass 1 (GPU VLM — Perception & Grounding ONLY):
   ├── Receives ~120-token Pass 0 chapter brief + symmetric [Before | At/After] transcript
   ├── Skips noise-masked keyframes
   ├── Outputs factual observations + OCR + 0..1000 marks ONLY (no imperative pedagogy)
   └── ~1.5–2× faster Colab runs, accurate marks/hotspots on the first pass
   │
   ▼
Pass 2 (Text-only, AFTER VLM — Pluggable: Gemini / local Qwen / deterministic fallback):
   ├── Synthesizes each Pass 0 semantic chapter from ALL its VLM frames + transcript
   ├── Reconciles cross-session discrepancies & updates traps / env notes
   ├── Writes station title, bigidea, term, term_desc, example, check, & step captions (t/d)
   │   while preserving exact VLM 0..1000 coordinates
   └── Exports Course Files/Syntax/Env legend into Review Cheat Sheet + station callouts
```

### Pass 0: Whole-Course Transcript Brief & Semantic Chaptering (`course_context.json`)
- **Input:** All `transcript_segments` across all videos (timestamped, compactly grouped by ~60s blocks) + slide deck titles. (A 6-hour lab series is ~60k–80k tokens—fits comfortably in a single Gemini Flash call, or per-video + merge on local Qwen.)
- **Output schema (`_cache/course_context.json`):**
  ```json
  {
    "environments": [
      {
        "canonical_cmd": "conda activate computational_physics",
        "variants": [
          {"cmd": "conda activate ppe_python", "sessions": ["Lab1_Intro.mp4"], "scope": "presenter_local"}
        ],
        "note": "Earlier Lab 1 recording used the lecturer's local env `ppe_python`; students should use `computational_physics`."
      }
    ],
    "files_and_syntax": [
      {
        "name": "resistor_ckt.csv",
        "role": "read_only_provided",
        "syntax_rule": "ComponentType_ComponentName (e.g., VoltageSource_acsource, Resistor_feeder)",
        "note": "Provided by lecturers; inspect structure only, do not create or modify."
      }
    ],
    "videos": {
      "Lab1_Intro.mp4": {
        "chapters": [
          {
            "start_sec": 0,
            "end_sec": 420,
            "title": "Inspecting pre-made resistor_ckt.csv syntax",
            "mode": "file_inspection",
            "brief": "Lecturer opens provided read-only CSV in Excel to explain ComponentType_ComponentName naming.",
            "skip_vlm": false
          }
        ]
      }
    }
  }
  ```
- **Supported `mode` values:** `student_workflow`, `file_inspection`, `concept_explanation`, `presenter_setup`, `troubleshooting`.
- **Smart keyframe triage:** Keyframes inside chapters with `skip_vlm: true` (Zoom setup, waiting, lecturer fixing personal Windows paths) are skipped or capped before GPU inference.

### Pass 1: VLM as a Pure Perception & Grounding Engine
- **Prompt changes (`build_vlm_keyframe_prompt()` in `src/course_pipeline/bundle_builder.py`):**
  1. **Inject Pass 0 context (~120 tokens):** video name, timestamp, current chapter `title`, `mode`, `brief`, plus any matching `files_and_syntax` / `environments` entries.
  2. **Fix transcript windowing via shared `build_transcript_window()` helper:**
     - Match by interval overlap (`seg.end_sec >= t - before_sec and seg.start_sec <= t + after_sec`), default `before_sec=45, after_sec=45`.
     - Split symmetrically so the timestamp boundary is explicit and never truncated at `t`:
       `[Before frame]: <tail 600 chars>\n[At/After frame]: <head 800 chars>`
  3. **Strip pedagogy from the VLM schema** (stop forcing `"<3-7 word imperative step title>"`, `key_concept`, `trap`, `check` on every frame). Request factual visual grounding only:
     ```json
     {
       "kind": "GUI_ACTION" | "GUI_INSPECTION" | "TERMINAL" | "WHITEBOARD" | "SLIDE_ANNOTATED" | "SLIDE" | "OTHER",
       "app_or_topic": "<window/app name or whiteboard topic>",
       "observed_change": "<neutral factual description of what is shown or changed; never invent edit instructions>",
       "ocr_cmd_or_values": "<exact terminal command, path, cell text, or equation visible on screen, else empty>",
       "is_presenter_local": false,
       "marks": [{"kind": "box|circle|click|type|highlight|arrow", "label": "<short factual label>", "box_2d": [0, 0, 0, 0], "role": "v|c|r|k|g|a"}],
       "hotspot": null
     }
     ```
     - Only ask for `hotspot` when Pass 0 chapter `mode == "student_workflow"` (and `!compact`).
     - Reduces VLM output tokens from `520` to `~280` → **~1.5–2× faster Colab GPU runs**.
  4. **Backward compatibility:** `parse_vlm_response()` accepts **both** the legacy schema (`GUI_DEMO`, `action_title`, `summary`, `details`, `cmd`) and the new perception schema (`GUI_ACTION`/`GUI_INSPECTION`/`TERMINAL`, `observed_change`, `ocr_cmd_or_values`) so existing cached `vlm_results.jsonl` files work seamlessly.

### Pass 2: Whole-Session & Cross-Session Metro Synthesis (`src/course_pipeline/synthesizer.py`)
- **Input:** `course_context.json` + full `transcript_segments` + all `vlm_results.jsonl` records (new or legacy).
- **What it produces before `export_to_metro_guide()`:**
  1. **Semantic stations** aligned to Pass 0 chapters (replacing `_chunk_video_events()`'s 20-minute bucketing and `[0]`-picking whenever Pass 0 chapters exist).
  2. **Pedagogically accurate station fields** synthesized from *all* frames + transcript in the chapter: `short`, `title`, `bigidea`, `term`, `term_desc`, `example`, `traps`, and high-signal domain `check` (no more 3B/7B throwaway MCQs per frame).
  3. **Mode-aware step captions (`t`, `d`) & mark labels** for `Kit.gui`/`Kit.board` — clearly framing `file_inspection` steps as *"Inspect..."* / *"Note syntax..."* and `student_workflow` steps as *"Run..."* / *"Click..."* while **never altering VLM `0..1000` coordinates**.
  4. **Cross-session discrepancy reconciliation:** Flags presenter-local commands (`ppe_python`, `D:\Fabian\...`), displays the canonical student command (`computational_physics`), and attaches explicit session-comparison callouts.
  5. **Course-level metadata (`bundle["course_reference"]`):** Carries the verified `environments` and `files_and_syntax` tables into Metro export.

---

## 4. Resolved Design Decisions

### 1. Where Should Pass 0 & Pass 2 Run? → Pluggable Backend in `synthesizer.py`
Implement `src/course_pipeline/synthesizer.py` with a 3-tier `--synth-backend auto|gemini|local_qwen|none` option shared across Colab and local CLI:
1. **`gemini` (preferred when `GEMINI_API_KEY` is set or via Gemini App Tasks):** Uses `gemini-2.5-flash` (1M context window; costs pennies per full course, runs in ~15s).
2. **`local_qwen` (zero-API-key Colab fallback):** Reuses the **already-loaded** Qwen model on the Colab L4 in text-only mode (no image tokens) for Pass 0 (per-video outline + cross-session merge) and Pass 2 (per-chapter synthesis) before unloading it—zero extra model downloads, zero API key required.
3. **`none` (deterministic fallback):** Falls back cleanly to improved deterministic bundling so offline unit tests and barebones runs stay fast and self-contained.

**Fast iteration workflow:** Because `_cache/*_transcript.json` and `_cache/vlm_results.jsonl` are persisted to Drive, you can run `task_entry.py build --from-cache ... --synth-backend gemini` locally to regenerate an entire guide in ~15 seconds without re-running Colab GPUs.

### 2. How Should File & Syntax Legends Be Rendered in Metro?
Avoid repeating a large legend card on every station (keeps ADHD-first visual density clean):
1. **Course-wide reference in Review → Cheat Sheet (`r-cheat` in `metro_export.py`):** Add a compact **"Files, Syntax & Environments"** block at the top of `r-cheat` grouping:
   - *Read-only lecturer inputs* vs. *Student-edited/created files* + syntax rules (e.g., `ComponentType_ComponentName`),
   - *Canonical vs. recording-local commands/envs* (e.g., `computational_physics` vs. Lab 1's `ppe_python`).
2. **Targeted station callouts:** Only on stations that touch a read-only file or contain a cross-session env/command mismatch, prepend a single-line callout (`Read-only input` or `Env note`) in the station's `.traps` section.

### 3. Colab Default VLM Model
- **Default for L4 (24GB):** Upgrade from `Qwen/Qwen2.5-VL-7B-Instruct` to **`Qwen/Qwen3-VL-8B-Instruct`** (stronger GUI OCR and `0..1000` grounding at ~16–18 GB BF16; 4-bit fallback on T4 16GB).
- **Loader fix:** Replace hardcoded `Qwen2_5_VLForConditionalGeneration` with `AutoModelForImageTextToText` in both `colab/process_course_folder.ipynb` and `src/course_pipeline/colab_runner.py`, and ensure `transformers` in Cell 1 supports Qwen3-VL.
- **Skip `Qwen4-35B-A3B` tiering for now:** Once Pass 0 + Pass 2 own cross-session semantics and pedagogy, an 8B grounder is fast, reliable, and avoids brittle A100-only branching.

---

## 5. File-by-File Implementation Plan

| File | Changes |
|---|---|
| `src/course_pipeline/bundle_builder.py` | Add `build_transcript_window()` (interval overlap + symmetric `[Before \| At/After]` truncation); update `build_vlm_keyframe_prompt()` to accept optional `chapter_context` and emit neutral perception schema; keep `parse_vlm_response()` backward-compatible with legacy + new schemas; support Pass 0 semantic chapter boundaries in `build_course_bundle()` alongside deterministic fallback. |
| `src/course_pipeline/synthesizer.py` *(new)* | Implement Pass 0 (`build_course_context`) and Pass 2 (`synthesize_bundle`) with pluggable `gemini`, `local_qwen`, and `none` backends, JSON schema validation, and coordinate-preservation guarantees (VLM `marks` boxes are never mutated). |
| `src/course_pipeline/metro_export.py` | Render `bundle["course_reference"]` (Files, Syntax & Environments) at the top of `r-cheat`; render `read_only` / `env_note` callouts cleanly on relevant stations; support `GUI_ACTION` / `GUI_INSPECTION` / `TERMINAL` step framing. |
| `colab/process_course_folder.ipynb` | Switch to `AutoModelForImageTextToText` + `Qwen/Qwen3-VL-8B-Instruct` default; add Pass 0 before VLM loop and Pass 2 before export (checkpointed to `_cache/course_context.json`); replace inline `±20s` logic with shared helpers. |
| `src/course_pipeline/colab_runner.py` | Deduplicate VLM loop to call shared helpers from `bundle_builder.py` / `synthesizer.py`; switch to `AutoModelForImageTextToText` + `Qwen/Qwen3-VL-8B-Instruct` default. |
| `src/course_pipeline/gemini_pipeline.py` | Run Pass 0 before keyframe analysis, pass `chapter_context` + symmetric transcript window to `_analyze_keyframe_gemini()`, and run Pass 2 before export. |
| `src/course_pipeline/task_entry.py` | Add `--synth-backend` and `--from-cache` support to `build` so cached Colab runs can be re-synthesized locally in seconds without re-running GPU extraction. |
| `tests/` | Add unit tests for symmetric transcript windowing (verifying `±60s` never drops speech at `t`), neutral + legacy VLM parsing, Pass 0 chapter-based bundling, coordinate preservation during Pass 2 synthesis, and `r-cheat` Files/Syntax/Env rendering. |

---

## 6. Verification Plan
1. Run existing + new unit tests: `PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"`.
2. Re-synthesize the existing **Computational Physics Lab** `_cache/` (transcripts + `vlm_results.jsonl`) locally via Pass 0 + Pass 2 (`--synth-backend gemini`) and confirm:
   - `resistor_ckt.csv` is explicitly described as a **read-only lecturer-provided input** explaining `ComponentType_ComponentName` syntax (no imperative "Put ... on the left branch").
   - `conda activate ppe_python` is flagged as presenter-local from an earlier recording while `conda activate computational_physics` is highlighted as the canonical student command.
   - Stations follow actual lecture topic transitions instead of arbitrary 20-minute buckets named after frame `[0]`.
3. Validate the exported Metro guide with `tools/check.py`, `tools/audit_marks.py`, and `tools/build.py`.
