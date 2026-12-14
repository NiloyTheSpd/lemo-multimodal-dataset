# Lemo-Opuscar Multimodal Dataset

Production pipeline that builds a **multimodal SFT dataset** for training a
code-to-film model on **Lemo-Opuscar** (stateless `render(t)` filmmaking):
natural-language instruction + real demo frames → treatment → complete,
deterministic HTML/Canvas/WebGL implementation.

**Original demos are first-class training data.** For every eligible style we
collect STYLE.md, DEMO.md, the *complete* demo source tree, the *original*
rendered film (GitHub Releases 1080p, fallback: sha256-verified 720p Pages
cut), extract the **entire film at 1 FPS with timestamps**, extract original
audio, and build image-conditioned records whose targets are the complete
original code. Synthetic variants are always labeled synthetic.

Target model (training is a later phase, NOT done here):
`OpenUncensored/Qwen4-35B-A3B-Uncensored` — HF safetensors checkpoint
`Qwen4MoeForConditionalGeneration` is the training artifact; the Q8_0 GGUF +
mmproj BF16 are inference artifacts. See `reports/model_compatibility.md`
(Unsloth support for this architecture is **UNVERIFIED** — probe steps given;
projector = `model.visual.merger`, 6 tensors).

## Quickstart

```bash
python3 -m venv .venv --system-site-packages
.venv/bin/pip install -r requirements.txt
.venv/bin/playwright install chromium   # or point PLAYWRIGHT_CHROME at system chromium

# 1. Inspect sources (clone or --repo-source <existing clone>)
.venv/bin/python scripts/inspect_sources.py --repo-source /path/to/lemo-opuscar

# 2. Pilot (5 representative styles, incl. browser determinism check L1)
.venv/bin/python scripts/build_dataset.py --pilot --browser-validate

# 3. Full run: all 99 catalog styles
.venv/bin/python scripts/build_dataset.py --all --browser-validate

# 4. Model/mmproj compatibility report
.venv/bin/python scripts/check_model_compatibility.py
```

Individual stages (`collect`, `extract_media`, `extract_frames`, `analyze`,
`build_original`, `synthesize`, `build_multimodal`, `validate`, `export`) are
thin wrappers over the same per-style checkpointed pipeline; reruns resume
(`--force` to redo). Per-style subsets: `--styles woodcut microgame`.

Progress/state: `data/checkpoints/<slug>.json`, `manifests/dataset_manifest.json`.

## Record types (per original demo)

| Task | Inputs | Target |
|---|---|---|
| `original_reconstruction` | brief + STYLE.md (text) | treatment + complete original code |
| `multimodal_visual_reconstruction` ×2 | 5 real frames (1 FPS window) + request | complete original code |
| `style_understanding` ×2 | 3 real frames | grounded style analysis |
| `timeline_understanding` | ≤10 ordered frames + timestamps | shot/timeline description (no invented intermediate motion) |
| `code_understanding` | file inventory | grounded implementation anatomy |
| `style_transfer_new_subject` | reference frame(s) + new subject | NEW treatment + complete code (origin labeled derived) |
| `synthetic_new_subject` ×3, `synthetic_mutation` ×2 | refs + plan | controlled-mutation complete projects (labeled synthetic) |

Assistant target = treatment + shot/timeline/audio plan + **every text file
verbatim fenced by path** + render instructions. Binary assets are inventoried
with sha256 in manifests, not inlined.

## Layout

```
config/            sources/frames/generation/validation/training_format.yaml
lemo_dataset/      config, provenance (licenses), extract, media (ffmpeg),
                   analyze, windows, builders, synthesize, validate,
                   split, export, compat, pipeline (+ determinism_check.mjs)
scripts/           CLI wrappers (names per spec)
data/raw/          upstream clone (commit pinned in every record)
data/original_videos|original_audio|extracted_frames|training_images/
data/validated/    canonical records <slug>.jsonl
data/hf_export/    train/validation/test (.jsonl chat format + _raw) + statistics.json
manifests/         per-style frames/analysis/inventory + dataset manifest
reports/           model compatibility report, dataset card, audit
tests/             pytest (provenance, windows/split, media, builders, validate)
```

## Multimodal format (verified against the checkpoint)

HF export lines are chat messages for the checkpoint's own remote-code
`Qwen4VLProcessor` (`trust_remote_code=True`): user content parts include
`{"type":"image","image":"<abs path>"}`; one
`<|vision_start|><|image_pad|><|vision_end|>` placeholder per image is expanded
in token space via `grid_thw` (patch 16, merge 2). Image-token estimate per
still ≈ `ceil(w/16)*ceil(h/16)/4` (1920×1080 ≈ 2040). Assistant-only loss
masking is provided by the checkpoint's segment encoder (`to_tokens_and_labels`).

## Validation tiers (never faked)

- **L0 static**: DUR/render/READY present; no `Math.random(`/`Date.now(`.
- **L1 browser**: upstream `core/render/still.mjs` primitives in ONE session —
  `render(5);render(2);render(5)` pixel-identical or not. Fonts via each
  demo's `tools/fonts.sh`; repo root served so `/core/...` imports resolve.
- **L2 source-vs-render**: MSE of re-rendered still vs film frame at same t.
  Known finding: some styles' released film diverges from current repo code
  at some timestamps (e.g. woodcut t=5 pull-back, MSE≈3348, while t=6 matches
  at MSE≈40). Scores are stored per record as evidence, not smoothed over.

## Licensing

Per-file from upstream `LICENSE` + `REUSE.toml`: code MIT; docs CC-BY-NC 4.0;
films/posters/stills CC-BY 4.0. Six TTS voice tracks are excluded from the
film grant (`chalkboard`, `circuit-board`, `desktop-flythrough`,
`isometric-picture-book`, `printed-long-take`, `news-package`); Clawd and
third-party-mark files carry no usable licence. Research profile includes
everything except no-licence items (flagged in manifests); commercial profile
excludes NC docs, excluded voices, Clawd/third-party-mark material. Every
included/excluded file is audited in `manifests/`.

## Training & GGUF export (`training/`)

Selected workflow (evidence-based, see `reports/training_strategy.md` +
`reports/independent_audit.md`): HF safetensors + Unsloth FastVisionModel
(qwen4_moe supported on upstream main; `training/unsloth_probe.py` gates the
installed release) → LoRA with vision tower + 41GB PLE engram frozen →
**merged standalone checkpoint** → llama.cpp convert (arch `qwen4exp`) →
full quantization matrix (28 candidates down to Q1_0/IQ1-class, gated
PASS/EXPERIMENTAL/FAILED) + mmproj from the same checkpoint →
`validate_export` load tests → publish to HF Hub (private repos, measured
SHA256 verification, `training/hf_publish.py`). Workflow A (direct Q8_0 GGUF
packed training) is implemented as an optional **text-only** stage — it
cannot train vision; B (safetensors) is primary for multimodal.
Colab notebook: `training/colab.ipynb`. This machine (6GB GPU) cannot run
the 113.6GB checkpoint — training must run on A100-80GB/H100-class hardware;
all gates/dry-runs are verified locally.

## Known limitations (honest)

- Synthetic expansion is controlled mutation (title/palette/duration) of
  working originals — renderable and style-faithful, but it is a floor for
  new-subject generalization, not LLM-authored films. The interface accepts
  future generated projects unchanged.
- Full-quality film = Releases 1080p asset when present; otherwise the
  sha256-verified 720p Pages cut (`source_tier` recorded per record).
- Unsloth/mmproj conversion for `qwen4_moe` is unverified (see compat report);
  no training is performed by this pipeline.
- Processor smoke gate **passed** (`scripts/processor_smoke.py`,
  `reports/processor_smoke.json`): with transformers 5.27.1 stable + torch,
  the checkpoint's remote-code `Qwen4VLProcessor.apply_chat_template`
  expands our 5-image record to 2,880 image tokens with real `pixel_values`
  [11520, 1536]; encoder labels mask system/user/images and train only
  assistant content. Note: complete-code assistant targets are long
  (woodcut multimodal record ≈123k tokens at placeholder stage) — the
  trainer must pick a sequence-length/packing strategy; records themselves
  are intentionally untruncated per spec.
