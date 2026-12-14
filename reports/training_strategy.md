# Training & Export Strategy — Qwen4-35B-A3B-Uncensored handlers

Evidence base (Dec 2026, all fetched/parsed live):
- HF safetensors index + shard headers: 1,466 tensors, total_size 113.65GB bf16
  (`training/tensor_inventory.py` → reports/tensor_inventory.json).
- Real GGUF header (OpenUncensored Q8_0, 59.4GB): `general.architecture=qwen4exp`,
  882 tensors, `per_layer_token_embd.weight [128,160003584]` type Q8_0,
  `qwen4exp.ple.*` metadata complete, no split keys (single-file packaging),
  separate `mtp-*.gguf` + `mmproj-…-BF16.gguf` (0.9GB) sidecars.
- Unsloth source @3592d51d586902a624943546988e4bce82dc150c (sparse checkout):
  `gguf_packed_archs.py` EXTRA_GGUF_ARCHS has `qwen4exp` (not plain `qwen4`);
  load hook swaps n-gram module to `UnslothFrozenTableEmbedding` on a
  `FrozenTableStore` mmap of `per_layer_token_embd.weight`, validates
  head_vocab_sizes/offsets/multipliers against GGUF metadata (raises on
  mismatch), exports decoded rows on save. `vision.py` supported list includes
  `qwen4_moe` (with tokenizer-compat handling); `save.py` has qwen4_moe +
  mmproj GGUF export. `gguf_packed.py` has NO vision-tower/mmproj handling.
- llama.cpp master (db5c8a04): `conversion/qwen4exp.py` registers HF archs
  `Qwen4MoeForConditionalGeneration`/`Qwen4MoeForCausalLM` (+Exp/CausalLM) →
  `model_arch=QWEN4EXP`; converter flags `--mmproj`, `--mtp`, `--ple-only`,
  `--no-ple {f16,bf16,q8_0,...}` outtypes. Runtime engram swap: `--ple <file>`
  (alias `--shard`); SSD mmap via `--load-mode mmap --lazy-mode on
  -ot per_layer_token_embd=CPU`.
- Unsloth docs (qwen4.md, dynamic GGUFs): Dynamic quants are **PTQ only**
  ("We do NOT use QAT or QAD"); Gemma-3 comparison: Unsloth PTQ ≥ Google QAT
  at equal size on their benchmarks. Engram precisions/sizes: BF16 40.96GB,
  Q8_0 21.76GB, Q5_1 15.36GB, IQ4_NL 11.52GB; Unsloth packaging puts engram
  as the LAST split shard (verified: their Q8_0 shard-2 = 21.76GB,
  BF16 shard-3 = 40.96GB, UD-IQ* shard-2 = 11.52GB).

## Selected workflow (exact)

1. **Base**: HF safetensors `OpenUncensored/Qwen4-35B-A3B-Uncensored` (NOT the
   GGUF — GGUF is inference-only; Q8_0 weights are quantized, not trainable
   master weights).
2. **Trainer**: Unsloth `FastVisionModel` (safetensors route — the only route
   that trains vision components; packed-GGUF route is text-only).
   Gate: `training/unsloth_probe.py` must pass in-env first (installed
   release parity with main).
3. **Method**: LoRA (r32 default) on LM modules. Frozen: vision tower blocks
   (`model.visual.blocks.*`), PLE engram (`...ple_embedding.ngram_embedding.*`,
   128 tensors / 41GB), MTP head. Merger (`model.visual.merger.*`, 6 tensors):
   frozen by default, `--train-merger` to train (small alignment layer).
   Assertions in train_sft.py fail loudly if engram is trainable or if LoRA
   matches zero modules.
4. **Merge (mandatory)**: `merge_and_unload()` → standalone merged HF
   checkpoint (+ processor + remote-code files). Adapter-only output is
   flagged non-deliverable. `training/checkpoint_diff.py` post-hoc verifies
   engram intact + merger changed/unchanged as intended.
5. **Export**: llama.cpp `convert_hf_to_gguf.py` (arch qwen4exp) →
   BF16 master; `llama-quantize` → Q8_0/Q6_K/Q5_K_M/Q4_K_M;
   `--mmproj` from the SAME merged checkpoint; optional `--ple-only`
   separate engram file; optional `llama-gguf-split` shards.
   Each artifact parsed by `training/gguf_inspect.py` (arch + engram checks).
6. **Validate**: `training/validate_export.py` — metadata, engram exactly
   once per package, tensor-name sets equal across variants, sha256 manifest,
   and (on the export machine) llama-cli text + llama-mtmd-cli image loads.

Why not GGUF-direct training? It exists for arch `qwen4exp` (packed load,
frozen engram via FrozenTableStore) and is a valid TEXT-ONLY LoRA route, but
`gguf_packed.py` contains no vision/mmproj handling — it cannot train the
vision tower or merger, so it cannot meet the multimodal requirement alone.
Why not full fine-tune? 113.6GB bf16 + grads + AdamW ≈ 500GB+ optimizer
envelope; even LoRA needs the frozen base resident (bf16 113.6GB, or 4-bit
~30-40GB with engram care). A3B active params cut compute, not residency.

## Engram decision (freeze — by design, not by omission)

- Role: hash-indexed n-gram lookup table (10M n-gram entries) feeding layer 1
  (PLE) via conv/key/query/value projections. The table itself is a lookup
  dictionary, not a transformer weight matrix.
- Trainable via LoRA? No — LoRA targets linear modules; embedding tables need
  `modules_to_save`/full FT. Full FT of 20.48B params: ~41GB weights (bf16)
  + 41GB grads + 82GB Adam moments (fp32 x2) ≈ 164GB extra, for a lookup
  table whose rows are sparsely touched by hash — poor value, high risk.
- Unsloth's own GGUF path freezes it (FrozenTableStore, mmap, decoded export).
  We mirror that: freeze in safetensors path, verify byte-identity after
  merge (checkpoint_diff), quantize only at export (Q8_0 default for
  Q6/Q8 tiers, IQ4_NL-class for ≤Q4 tiers per Unsloth packaging evidence;
  swappable at runtime via `--ple`).
- If a future experiment wants engram training: full FT of
  `ple_embedding` only (freeze everything else) on ≥160GB memory class
  hardware, with row-sparse optimizers — explicitly out of current scope.

## QAT vs PTQ+imatrix decision

**Decision: PTQ with imatrix calibration. No QAT.**
- Unsloth offers no QAT for qwen4 (their Dynamic program is PTQ; docs state
  this explicitly and publish Gemma-3 QAT-vs-PTQ results favoring PTQ at
  equal size). llama.cpp has no QAT training path for qwen4exp.
  TorchAO-style QAT would be a research project on a 57B multimodal MoE with
  a 41GB frozen table — unjustifiable risk to the export contract.
- Imatrix: build calibration corpus from OUR distribution
  (`training/imatrix_build.py`: chat-rendered SFT records, style-stratified).
  Limitation stated plainly: llama-imatrix calibrates on text only; image
  activations cannot be calibrated with current tooling.
- Expected quality anchors (Unsloth measured, UD quants on their eval suite):
  Q8_K_XL ≈ BF16 (KLD 0.017), Q6_K_XL KLD 0.025, Q5_K_XL 0.028, Q4_K_XL 0.038,
  IQ4_XS 0.053, Q3_K_XL 0.057, IQ2_XS 0.16. Our standard llama.cpp quants
  (no UD tuning) will differ somewhat; validate_export + spot inference
  checks are the gate, not this table.

## Variants, sizes, device matrix (measured where available)

Reference sizes measured from HF repos (GB, decimal):
OpenUncensored single-file: Q8_0 59.40 (incl. engram Q8_0 21.76), Q6_K 51.01,
Q4_K_M 36.01; mmproj BF16 0.90; MTP separate (BF16 3.76) — note Unsloth embeds
MTP in-quant; either packaging loads in current llama.cpp (ours: embedded via
converter default, validated by tensor inspection).
Unsloth UD totals (incl. engram, for cross-check): UD-Q8_K_XL 62.3,
UD-Q6_K_XL 52.2, UD-Q5_K_XL 43.2, UD-Q4_K_XL 36.2, UD-IQ4_XS 32.0,
UD-Q3_K_XL 30.9, UD-IQ2_XS 24.5, UD-IQ1_S 21.3.

| Variant | Disk (est.) | Engram type | Min RAM/VRAM class* | CPU-only | Notes |
|---|---|---|---|---|---|
| Q8_0 | ~59GB | Q8_0 (21.8GB) | 41GB (Unsloth table) | yes, slow | max fidelity; needs engram on SSD mmap |
| Q6_K | ~51GB | Q8_0 | 29–31GB | yes | sweet spot high-end desktop |
| Q5_K_M | ~42GB | Q5_1 (15.4GB) | 26–28GB | yes | |
| Q4_K_M | ~36GB | IQ4_NL-class (11.5GB) | 21–25GB | yes | recommended default (24GB GPUs) |
| Q3_K_M (optional) | ~31GB | IQ4_NL | 17–19GB | yes | 16GB GPUs, short ctx |
| IQ2_XS (optional, via Unsloth UD only) | ~24.5GB | IQ4_NL | 12–16GB | yes | quality drop; looping caveats at ≤2bit per Unsloth docs |

*Unsloth published `RAM+VRAM` classes assume engram mmap'd from SSD
(`-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on`); without
that, add engram size to RAM/VRAM. Split files ≠ smaller models: shards of
one quant must stay together (engram shard last in Unsloth packaging;
absolute shard completeness validated by validate_export).
llama.cpp split tool splits in tensor order; for engram-last packaging use
Unsloth's converter output or single-file quants (valid, simpler) —
both supported by our export script paths.

## Multimodal / mmproj decision

- Vision tower frozen, merger optionally trainable, LM LoRA. This matches
  the data: 5,284 real 1-FPS frames across 99 styles teach recognition +
  reconstruction; the LM must learn to *use* visual features (projector
  alignment already pretrained). Training the tower is out of scope/risk.
- mmproj: exported from the merged checkpoint with converter `--mmproj`.
  If merger stayed frozen AND checkpoint_diff proves merger tensors
  hash-identical to base, the stock BF16 mmproj is demonstrably compatible;
  otherwise the freshly exported one is mandatory (never pair a trained
  merger with a stock projector).
- Image inference gate: llama-mtmd-cli load test in validate_export
  (text-only load is NOT accepted as multimodal delivery).

## Validation gates (all scripted, none optional for the final run)

Pre-training: unsloth_probe → tensor_inventory → check_export →
processor_smoke → train_sft --dry-run → (in-env) FastVisionModel load +
freeze asserts.
Post-training: training_manifest (trainable counts, engram frozen count) →
checkpoint_diff vs base → merged index contains engram tensors.
Post-export: gguf_inspect every artifact → validate_export (arch, engram
exactly-once, name-set equality, sha256) → llama-cli text load →
llama-mtmd-cli image load with a real dataset frame.

## Honest status

Pipeline, notebook, probes, collator, export+validation toolchain: built
and locally verified (see independent_audit.md evidence list).
Actual fine-tuned weights: **not yet produced** — requires the Colab/GPU
run (`training/colab.ipynb` cells 6–11) on A100-80GB/H100-class hardware.
Any claim of a finished fine-tuned model before that run completes and
validate_export load tests pass would be fabrication.

---

# Addendum — Q8 GGUF workflows (A/B/C), BF16 necessity, full quant matrix, HF storage

## Workflow decision (re-evaluated against Unsloth source + docs)

| | A: Direct Q8_0 GGUF training | B: HF safetensors multimodal (SELECTED primary) | C: Hybrid transplant |
|---|---|---|---|
| Load | `FastVisionModel.from_pretrained(repo, gguf_file=Q8_0.gguf, gguf_packed=True)` — packed arch `qwen4exp` registered; load hooks present | `FastVisionModel.from_pretrained(safetensors, trust_remote_code=True)`; `qwen4_moe` in vision list | A for LM + B for vision, then transplant |
| Vision trainable? | **No evidence** — packed builder is text config (`qwen4_exp_text`); `gguf_packed.py` has no vision/mmproj handling. In-env load test (`workflow_probe.py --load-test`) must prove/disprove visual params | Yes (tower/merger in the HF checkpoint) | Only the B leg trains vision |
| Engram | FrozenTableStore (frozen, mmap) — preserved, exported decoded | Frozen explicitly (freeze.py), hash-verified | Must be proven identical across legs |
| Output | Standalone GGUF via `save_pretrained_gguf` (requantized; engram planes preserved) | Merged HF checkpoint → llama.cpp convert (all quants + mmproj) | Re-export after transplant + full validation |
| BF16 needed? | No (59.4GB Q8_0 file; dequantized master = quantized values, no precision recovery claimed) | **Yes** (113.6GB; vision weights + merged deliverable exist only here) | Yes (for B leg) |
| Verdict | Optional TEXT-ONLY pre-stage | **Primary — only route meeting multimodal requirement** | Rejected unless mapping audit proves 1:1 tensor compatibility; name-matching is not proof |

`training/train_sft.py --backend gguf` implements A (text-only, loud warnings,
`save_pretrained_gguf` output). Do not claim vision training from A under any
circumstance. The in-Colab verdict is printed by `workflow_probe.py`.

## BF16 necessity per stage

| Stage | BF16 needed? | Why |
|---|---|---|
| A text LoRA stage | No | Packed GGUF dequantizes Q8_0 master weights in-place |
| B multimodal training | **Yes** | Vision tower + merger weights exist only in safetensors (mmproj GGUF is inference-shaped, no packed-vision loader) |
| Merged standalone checkpoint | **Yes** | Deliverable format is HF safetensors; merging LoRA into Q8 grid via packed path produces GGUF directly, not an HF checkpoint |
| Quantization | BF16 GGUF master (from converter) | Produced by conversion, not a separate download |
| mmproj export | From merged HF checkpoint | `--mmproj` converter flag on the merged dir |

## Full quantization matrix (28 candidates attempted-or-ruled-out)

llama-quantize type table verified against llama.cpp master: Q8_0, Q6_K,
Q5_K_M/S, Q4_K_M/S, Q4_0, Q4_1, IQ4_NL, IQ4_XS, Q3_K_M/S/L, IQ3_XXS/XS/S/M,
Q2_K, Q2_K_S, Q2_0, IQ2_XXS/XS/S/M, TQ2_0, IQ1_S (1.56bpw), IQ1_M (1.75bpw),
TQ1_0 (1.69bpw), PTQ1_0 (1.75bpw), Q1_0 (1.125bpw). `training/quant_matrix.py`
runs each: quantize (imatrix for IQ/K_M where recommended) → inspect
(arch/engram-type/bpw) → llama-cli arithmetic+coding probes →
llama-mtmd-cli image probe → vs-Q8_0 reference comparison → classification
PASS / EXPERIMENTAL (≤2-bit-class or engram <4bpw) / FAILED (reason kept).
Engram floor rule: variants whose `per_layer_token_embd` lands below 4bpw
are EXPERIMENTAL at best — Unsloth's own packaging never goes below
IQ4_NL (11.52GB) for the table. 1-bit-class = 1.125–1.75bpw nominal, reported
as such, never as "1-bit". Sensitive tensors (hyper-connections, PLE conv/gates)
keep converter/quantizer rules; matrix inspection records actual types.

## HF permanent storage (`training/hf_publish.py`, notebook cells 1b/11b)

- Token: Colab Secret `HF_TOKEN` via `userdata.get`, `login(add_to_git_credential=False)`,
  never printed/logged/committed (only `whoami()['name']` is printed).
- Repos (private by default, separate): `<user>/<prefix>-merged-hf`,
  `<user>/<prefix>-GGUF` (quants + mmproj + engram + SHA256SUMS + manifests),
  `<user>/<prefix>-dataset` (dataset type; only if licensing permits —
  docs CC-BY-NC, films CC-BY-4.0 with exclusions; default remains private).
- Uploads resumable (`upload_folder`); verification compares local sha256 to
  Hub LFS sha256 + sizes; `SHA256SUMS` generated in-folder. Versioning:
  periodic Trainer checkpoints (`--save-steps`) uploaded per version dir;
  nothing local is ever deleted by tooling; replacement verified before any
  manual cleanup. Preflight prints free disk; notebook asserts >130GB before
  the 113.6GB BF16 download (Workflow B) — quota/disk failure is loud.
