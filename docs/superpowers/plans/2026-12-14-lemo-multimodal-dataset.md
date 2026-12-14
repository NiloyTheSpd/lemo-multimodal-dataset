# Lemo-Opuscar Multimodal Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Production pipeline collecting all 99 Lemo-Opuscar styles (docs+code+original video/audio), 1 FPS timestamped frames, and genuinely multimodal SFT records (real images) + HF export + model/mmproj compatibility report. No training.

**Architecture:** Single `lemo_dataset` Python package (stdlib-first; PyYAML/Pillow/numpy/playwright), thin `scripts/*.py` CLIs, per-style checkpoint/resume, canonical raw JSONL → derived HF chat JSONL (Qwen4VLProcessor content parts) → optional Arrow. Validation tiers reported honestly (static / browser-determinism / source-vs-render), never faked.

**Tech Stack:** Python 3.15, ffmpeg/ffprobe 9.1, Chromium headless via playwright, GitHub Releases (1080p `films`) + Pages 720p fallback verified vs `films_repo.json` sha256.

**Spec:** `docs/superpowers/specs/2026-12-14-lemo-multimodal-dataset-design.md` + master prompt.

## Global Constraints
- Every eligible original demo (99 per catalog.json) included or explicitly audited as excluded with reason.
- Frames extracted from the *actual* original video at 1 FPS, timestamps preserved; derivatives never replace originals.
- Multimodal records carry real image payloads/references resolved by the processor; filenames-in-text never claimed as vision training.
- Complete code preserved, no truncation; `render(t)`/`DUR`/`READY` contract followed as found in each demo.
- Synthetic labeled synthetic; originals never substituted. Licenses tracked per file; six excluded TTS voice tracks + Clawd/third-party-mark flags honored.
- No model training; no fabricated Unsloth/mmproj compatibility.

## Review Focus
- A style whose full-quality release asset is missing → fall back to sha256-verified 720p, tier recorded.
- Video duration vs frame count mismatch (>±1s) → style flagged, not silently accepted.
- Demo code importing `/core/...` absolute paths → browser validation must serve repo root, else mark skipped with reason.
- A frame window exceeding context/image-token budget → packager refuses/splits, never drops silently.
- LicenseRef-Clawd / NC docs leaking into the commercial profile → profile filter test pins this.

---
### Task 1: Scaffold, config, provenance/license
**Files:** `pyproject.toml`, `config/*.yaml`, `lemo_dataset/config.py`, `lemo_dataset/provenance.py`, `tests/test_provenance.py`
**Interfaces:** `load_config(dir)->dict`; `sha256_file`, `license_for_path(relpath, reuse_rules)->(spdx, flags)`, `Profiles` filter.
- [x] Failing tests: sha256 known-vector; license classification (MIT code / CC-BY-NC md / CC-BY-4.0 film still / Clawd flag / NC excluded from commercial).
- [x] Implemented; tests pass.

### Task 2: Collection + extraction (styles, code, media, frames, audio)
**Files:** `lemo_dataset/extract.py`, `lemo_dataset/media.py`, `scripts/{inspect_sources,collect,extract_media,extract_frames}.py`, `tests/test_extract.py`
**Interfaces:** `discover_styles(repo)->[StyleInfo]` (catalog.json=99); `collect_code(style)->[CodeFile]` complete demo tree; `probe_video`, `download_film(slug,tier)`, `extract_frames_1fps`, `extract_audio`, `extract_derivatives`.
- [x] Tests with tmpdir fake video (ffmpeg lavfi): frame count≈duration, timestamps monotonic, audio wav written, sha256 verified vs films_repo.json logic on 720p.

### Task 3: Analysis + frame windows
**Files:** `lemo_dataset/analyze.py`, `lemo_dataset/windows.py`, `tests/test_windows.py`
**Interfaces:** `frame_stats(path)->{mean_rgb,brightness,palette}`; `timeline_diffs(frames)->[change scores]`; `make_windows(frames,size,stride)->[Window]`; `image_tokens(w,h)` (patch16/merge2).
- [x] Tests: window sizes 1/3/5/10, chronological order, token estimate, over-budget raises.

### Task 4: Original + multimodal builders
**Files:** `lemo_dataset/builders.py`, `scripts/{analyze,build_original,build_multimodal}.py`, `tests/test_builders.py`
**Interfaces:** `build_original_records(style,frames,windows)->[record]` Records 1–6 (reconstruction text+multimodal, style understanding, timeline, code understanding, style-transfer-to-new-subject w/ original refs); `to_hf_messages(record)` → Qwen4 chat content parts with `{"type":"image","image":path}`.
- [x] Tests: every record referencing images points to existing files; code_files complete vs source tree; synthetic never labeled original.

### Task 5: Synthetic expansion
**Files:** `lemo_dataset/synthesize.py`, `scripts/synthesize.py`, `tests/test_synthesize.py`
**Interfaces:** `mutate_project(files,plan)->files` controlled text/palette/duration mutations; `synthetic_records(style,plans)`.
- [x] Tests: mutated code still contains render contract; provenance origin correct; deterministic per seed.

### Task 6: Validation (static + browser determinism)
**Files:** `lemo_dataset/validate.py`, `scripts/validate.py`, `tests/test_validate.py`
**Interfaces:** `static_contract_check(files)->report`; `browser_determinism(repo,slug,times)->report` (playwright, serve repo root, render(5);render(2);render(5) pixel compare); `compare_frames(a,b)->mse`.
- [x] Tests: static check passes a fixture demo, flags Math.random()/Date.now(); browser tier skips cleanly when playwright absent.

### Task 7: Split, export, compatibility
**Files:** `lemo_dataset/split.py`, `lemo_dataset/export.py`, `lemo_dataset/compat.py`, `scripts/{build_dataset,export,check_model_compatibility}.py`, `tests/test_split_export.py`
**Interfaces:** `grouped_split(records,seed)->{train,val,test}` by lineage; `export_hf(records,out)` JSONL (+Arrow if datasets present); `inspect_target_model()->report dict+md` (HF API config/processor facts, Unsloth status=unverified unless evidenced, mmproj export plan).
- [x] Tests: no lineage leakage across splits; HF messages contain image parts; compat report contains no fabricated support claim.

### Task 8: Pipeline orchestration + pilot + scale
**Files:** `lemo_dataset/pipeline.py`, `scripts/build_dataset.py --all`, `README.md`, `reports/`
- [x] Pilot 5 styles (woodcut, microgame, silent-film, watercolor, brick-toy — all deterministic L1) (woodcut, microgame, silent-film, watercolor, brick-toy): collect→frames→audio→records→validate(pilot subset)→HF export; inspect outputs; fix findings.
- [ ] Scale to all 99 (running); audit manifest accounts for every style; final statistics + dataset card.
