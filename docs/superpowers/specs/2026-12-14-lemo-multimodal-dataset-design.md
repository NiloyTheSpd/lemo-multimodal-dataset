# Lemo-Opuscar Multimodal Dataset — Design

## Intent (from master prompt, approved as-is)
Build a production pipeline that collects **every eligible** Lemo-Opuscar style
(STYLE.md, DEMO.md, complete demo code, original rendered video+audio), extracts
the full video at **1 FPS with timestamps**, and builds genuinely multimodal SFT
records (real image payloads) teaching: instruction + frames → treatment →
complete deterministic `render(t)` code. Original demos are first-class training
targets. No training in this phase; no fabricated compatibility claims.

## Approaches considered
1. **Modular Python package + thin CLI scripts (chosen).** One `lemo_dataset`
   package (config/provenance/media/extract/analyze/windows/builders/synthesize/
   validate/split/export/compat/pipeline), `scripts/*.py` wrappers exactly as
   named in the prompt. Testable units, checkpoint/resume per style.
2. One monolithic script per stage — faster to write, impossible to test/resume
   per-style cleanly. Rejected.
3. Notebook pipeline — not reproducible/checkpointable. Rejected.

## Key decisions (builder calls, stated plainly)
- Python 3.15, stdlib-first; deps: PyYAML, Pillow, numpy (present), playwright
  (render validation; chromium already installed), `datasets` optional for Arrow
  export only. FFmpeg/ffprobe for media (present, v9.1).
- Clone target `data/raw/lemo-opuscar`; a pre-clone elsewhere may be symlinked
  in, recorded in provenance. Commit hash pinned in every record/manifest.
- Frame timestamps: probe video start_time + fps=1 filter output index; frame
  i (1-based file) timestamp = video_start + (i-1) seconds, cross-checked
  against duration; count must equal ceil(duration) ±1 or style is flagged.
- Originals kept untouched; training derivatives (max-edge resize, JPEG q85)
  under `data/training_images/`, referenced — never substituted — in records.
- Multimodal export = HF chat messages with real content parts
  `{"type":"image","image":"<path>"}` for `Qwen4VLProcessor` (verified from the
  checkpoint's `processing_qwen4.py`/`encoding_qwen4.py`: one
  `<|vision_start|><|image_pad|><|vision_end|>` placeholder expanded in token
  space via `grid_thw`, patch16/merge2/temporal2). Raw schema JSONL is the
  canonical store; HF export is derived, plus optional Arrow.
- Synthetic expansion = controlled, render-validatable mutations of original
  code (new on-screen title/subject strings, palette shift, duration) **plus**
  the prompt-synthesizer interface for future LLM-written variants. Synthetic
  is always labeled `origin=synthetic_*`, never passed off as original. Honest
  limitation documented: template mutations teach style transfer weakly; they
  are a floor, not the ceiling.
- Validation tiers: L0 static contract (DUR/render/READY, no unseeded
  randomness/wall-clock), L1 browser render+determinism (playwright/chromium:
  render(5);render(2);render(5) pixel-equal), L2 source-vs-render frame compare
  for originals. A tier not run is reported as `skipped`, never faked.
- Splits grouped by style lineage (all records deriving from one demo share a
  split), deterministic hash 90/5/5, plus held-out-style list.
- Licensing: per-file license tracking from repo LICENSE/docs; items without
  established eligibility are inventoried and flagged `license_unverified`,
  excluded from `commercial` profile, kept in `research` profile only with
  audit note. Nothing silently dropped.
- Target model facts (verified 2026-12-14 from HF API + config.json):
  `OpenUncensored/Qwen4-35B-A3B-Uncensored` safetensors (33 shards, bf16),
  `Qwen4MoeForConditionalGeneration`, vision tower 27 layers/1152h→2048,
  image_token 248056, `trust_remote_code` custom tokenizer/processor,
  transformers 5.26.0.dev0. GGUF Q8_0 + mmproj-BF16 are inference artifacts,
  **not** training checkpoints. Unsloth support for this exact architecture is
  **unverified** — the compat report must say so and give alternatives.

## Success criteria
Pilot (5 styles): real MP4s, full 1 FPS frames w/ timestamps, audio, all 6
record types/style where source supports, HF export loads image tensors via a
processor smoke test (or documented blocker), determinism spot-checks, audit
report. Then scale to all eligible styles.
