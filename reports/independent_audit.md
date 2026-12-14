# Independent Technical Audit — dataset pipeline + fine-tuning path

Reviewer stance: fresh audit of the previously built pipeline against primary
sources (checkpoint files, GGUF header bytes, Unsloth source + docs,
llama.cpp converter source). Every item below was verified by execution or
falsified. Severity: Critical = breaks training/usability, High = substantial
quality/compat loss, Medium = incomplete/risky, Low = maintainability.

Environment note: this machine has an RTX 3050 6GB + 15GB RAM. A 57B-param
(113.6GB bf16) training run **cannot execute here** — see Residual Blockers.
Everything below that could be executed locally was executed.

## Critical

### C1. Unsloth support was asserted as "UNVERIFIED" with no way to verify
- Before: compat report said unverified, no probe existed; a training launch
  could have failed deep in the run (custom remote-code processor, dev
  transformers pin).
- Evidence now: `training/unsloth_probe.py` fetched unslothai/unsloth@main
  (3592d51d586902a624943546988e4bce82dc150c): `gguf_packed_archs.py` registers
  arch `qwen4exp` with frozen-engram hook; `vision.py` lists `qwen4_moe`;
  `save.py` has mmproj handling. All checks true (reports/unsloth_probe.json).
- Fix: probe script + notebook gate (cell 3) that must pass in the training
  env before any training; workflow decision in training_strategy.md.
- Residual: pip-release vs main parity must be confirmed on the training GPU
  (probe does exactly this; notebook installs latest unsloth).

### C2. The 41GB PLE n-gram engram was completely unhandled
- Before: no mention in dataset/compat work except a generic "vision tower"
  note. Naive full-FT or naive merge/export would OOM, corrupt, or drop it.
- Measured now: HF tensors `layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`
  each [1250028,128] BF16 → 20,480,458,752 elements = 40,960,917,504 bytes
  (training/tensor_inventory.py, header probes; cross-checks index
  total_size 113.65GB and Unsloth's published engram table BF16 40.96GB).
  GGUF: single tensor `per_layer_token_embd.weight` dims [128,160003584],
  type Q8_0 in the reference Q8_0 file (parsed from real header bytes).
- Fix: freeze-always policy (training/freeze.py) matching Unsloth's own
  FrozenTableStore design; export validation asserts engram present exactly
  once per package (training/validate_export.py); post-training hash diff
  (training/checkpoint_diff.py, tested).
- Trade-off documented: engram frozen (not fine-tuned) — training it needs
  ~41GB grads + ~82GB Adam states bf16 and it is a hash-indexed lookup table;
  freezing preserves pretrained function exactly. This is also what
  Unsloth's packed-GGUF path does by design.

### C3. No standalone-model deliverable path (adapter-only risk)
- Before: no training/export code existed at all.
- Fix: `training/train_sft.py` merges by default (`merge_and_unload` →
  standalone HF checkpoint with remote-code files copied in, engram tensor
  count asserted in manifest); `training/export_gguf.py` REFUSES directories
  without config+safetensors index (an adapter dir cannot pass by accident).
  `--no-merge` prints an explicit not-a-deliverable warning.

## High

### H1. Timeline records silently dropped the film's tail frames
`frames[::step][:10]` — for a 59-frame film this yields frames at 0,5,…,45s
and drops 50–58s including the ending. Temporal coverage loss in every
timeline record. FIXED: evenly-spaced indices always including the last
frame (builders.py). NOTE: records built by the still-running full build
used the old code (already imported); a records+validate rebuild pass over
all checkpoints (no re-download) is required before final export — planned
and scripted via `--force` on records steps only.

### H2. Film tier mislabeling on re-runs (provenance integrity)
`download_film` returned an existing file labeled with the first tier tried,
so a previous 720p download could be recorded as release_1080p. FIXED:
sidecar `<slug>.film.json` written at download; sha256 against
`films_repo.json` decides when no sidecar exists.

### H3. Token-budget config existed but was never enforced; windows sized on original dims
`max_image_tokens_per_record` was dead config; FrameRef used 1920×1080 dims
while the processor sees 1024px derivatives (2040 vs 576 tokens/image).
FIXED: derivative dims recorded in pipeline (`train_width/height`),
`frames_to_refs` prefers them, builders shrink over-budget windows via
`assert_budget` instead of overflowing context silently.

### H4. Absolute paths baked into HF export (non-portable dataset)
Image paths were absolute (`/home/thespd/.../data/...`), breaking the
dataset anywhere else and leaking local layout. FIXED: relative `data/...`
paths; trainer resolves from project root (documented). Requires re-export
after the H1 rebuild pass.

### H5. Splitter degenerate at small N (all-to-train) and overshooting
First-under-target greedy put all 5 pilot lineages in train. FIXED:
deficit-fraction assignment (whole lineages still indivisible = no leakage).

### H6. Memory/feasibility estimate wrong by 41GB
Compat report estimated "~70GB weights" — measured total is 113.65GB bf16
because the engram was omitted. That error alone would have mis-sized the
training environment (e.g. choosing a 40GB GPU for bf16 LoRA). FIXED with
measured inventory numbers in compat + strategy reports.

### H7. Processor entry-point trap (silent label corruption risk)
`Qwen4VLProcessor(text=..., images=...)` re-tokenizes flat strings and loses
the anti-injection guarantee (processor itself warns). FIXED: collator uses
`apply_chat_template(tokenize=True, return_dict=True)` + encoder label walk;
alignment test with the real processor passes (pads -100, assistant
trainable, lengths exact). Documented in training_notes/collator docstring.

## Medium

- M1 Style-recognition task (spec Task E) missing; visual-understanding count
  was 1 vs target 2. FIXED: added `style_recognition` + second
  `style_understanding` record (14 records/style).
- M2 Audio: only decoded WAV kept, original compressed stream not copied.
  Lossless PCM decode is faithful; documented limitation, not changed
  (changing mid-build would split conventions across styles).
- M3 L0 static determinism check is a substring heuristic (false positives
  possible in strings). Documented; L1 browser one-session test (upstream
  still.mjs primitives) is authoritative and now runs for every style.
- M4 L2 nearest-frame matching can mismatch during fast camera moves
  (observed: woodcut t=5 render vs film pull-back timing, MSE 3348 while
  t=6 MSE=40). Scores preserved per record as evidence; methodology noted.
- M5 Synthetic expansion is controlled mutation (title/palette/duration).
  Honest ceiling documented in README; interface accepts LLM-authored
  variants unchanged. Not silently stronger than it is.
- M6 No imatrix/QAT analysis existed. FIXED: strategy report decision
  (PTQ + imatrix from our distribution; QAT unsupported by Unsloth for this
  arch — their docs state Dynamic quants are PTQ and benchmark ~equal/better
  than QAT at same size) + `training/imatrix_build.py` (text-only tooling
  limit stated).
- M7 mmproj verification was hand-wavy. FIXED: export from the SAME merged
  checkpoint via converter `--mmproj`; if merger frozen in training,
  hash-compare merger tensors vs base (`checkpoint_diff.py`, tested) before
  reusing stock mmproj; validate_export load-tests image input when
  llama-mtmd-cli is available (skipped-with-reason otherwise).
- M8 No Colab notebook existed. FIXED: `training/colab.ipynb` (14 cells,
  gates first, training cell 6, export/validate cells 9–11).

## Low

- L1 imatrix_build record counter printed rounds instead of chunks (fixed).
- L2 gguf_inspect type map is partial for exotic types (falls back to id).
- L3 smoke-test deps (transformers/torch/xgrammar/torchvision/tiktoken)
  were undocumented; added to requirements/pyproject extras.

## What was verified by execution in this audit
- tensor_inventory.py: live header probes → engram totals exact (above).
- gguf_inspect.py: parsed the real OpenUncensored Q8_0 header (64MB range
  fetch): arch=qwen4exp, file_type=MOSTLY_Q8_0, engram tensor [128,160003584]
  type Q8_0, 882 tensors, no split metadata (single-file packaging).
- unsloth_probe.py: all six upstream checks true at unsloth main 3592d51.
- train_sft.py --dry-run: real processor encodes records; batch shapes OK.
- collator alignment test (real processor, CPU): pads masked, labels exact.
- export_gguf.py --dry-run: exact llama.cpp commands emitted; merged-dir
  refusal logic tested on fixtures.
- validate_export.py on synthetic GGUF: engram/arch checks pass, load tests
  correctly reported skipped-with-reason.
- checkpoint_diff.py: identical→unchanged; modified merger→detected.
- Dataset pipeline: 24/24 pytest; pilot 5/5 styles browser-deterministic.

## Residual blockers (cannot be fixed in this environment)
- B1 GPU: RTX 3050 6GB + 15GB RAM cannot load this checkpoint at all
  (113.6GB bf16 / ~57B params). Actual SFT + conversion must run on
  Colab A100-80GB/H100-class (notebook provided). No trained weights are
  claimed by this audit.
- B2 Installed-unsloth parity with main must pass the probe gate on the
  training machine (scripted).
- B3 Engram-offload training residency (safetensors route) must be confirmed
  on the training GPU at the preflight print; if the loader places engram
  shards on-GPU, use --load-in-4bit/multi-GPU or the packed-GGUF text stage
  for LM-only passes. Scripted warnings, not silent.

## Addendum — second audit pass (Q8 workflows, quant breadth, HF storage)

- C4 (Critical, fixed in tooling): No permanent model storage existed — Colab
  ephemeral disk would lose a 113.6GB checkpoint. FIXED: `training/hf_publish.py`
  (Colab-Secret token, private-by-default separate repos for merged checkpoint /
  GGUF / dataset, resumable uploads, LFS-sha256 verification, SHA256SUMS,
  versioned periodic Trainer checkpoints via `--save-steps`) + notebook cells
  1b/1c/11b with disk preflight (>130GB assert before BF16 download).
- H8 (High, fixed in tooling): Quantization plan stopped at Q4_K_M. Verified
  full llama-quantize candidate set (28 types incl. Q1_0 @1.125bpw, TQ1_0,
  PTQ1_0) against llama.cpp master; `training/quant_matrix.py` now attempts
  every candidate with per-variant gates (inspect engram type/bpw, load +
  arithmetic/coding probes, image probe, vs-Q8_0 comparison) and honest
  PASS/EXPERIMENTAL/FAILED classification. Engram <4bpw ⇒ EXPERIMENTAL cap.
- H9 (High, documented): BF16 download is 113.6GB — quota/disk risk was
  unstated. Workflow A (Q8_0 packed, 59.4GB, text-only) avoids it for the LM
  stage; B requires it (vision weights only in safetensors). Preflight asserts.
- M9 (Medium): Hybrid workflow C (transplant packed-trained LM into HF
  checkpoint) is name-matching territory — rejected by default; allowed only
  with a proven 1:1 tensor mapping audit (`workflow_probe.py` gates this).
- M10 (Medium): "1-bit" labeling — IQ1_S/M are 1.56/1.75bpw, Q1_0 is 1.125bpw
  (gguf GGML_QUANT_SIZES math in training/quant_types.py, tested). Reports
  must use bpw, not "1-bit", for these tiers.
- Residual (unchanged): B1/B2/B3 above — actual training/export run requires
  the Colab GPU environment; notebook v2 (19 cells) encodes every gate.
