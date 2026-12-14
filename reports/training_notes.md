# Training notes (verified facts, Dec 2026)

## Checkpoint & format (verified live + by smoke test)
- Train on `OpenUncensored/Qwen4-35B-A3B-Uncensored` **safetensors** (bf16, 33 shards).
  The Q8_0 GGUF is an inference artifact, never a training checkpoint.
- Architecture `Qwen4MoeForConditionalGeneration`; LM hidden 2048, 40 layers,
  256 experts / 8 per tok, vocab 248320, context 1,048,576.
- Vision tower `model.visual.blocks.*` (324 tensors, 27 layers, hidden 1152 → out 2048);
  projector `model.visual.merger.*` (6 tensors). Patch 16, spatial merge 2, temporal patch 2.
- Processor is **remote code from the checkpoint** (`Qwen4VLProcessor`,
  `trust_remote_code=True`): `processing_qwen4.py` + `encoding_qwen4.py` +
  `tokenization_qwen4.py` (tiktoken BPE). Loads under transformers 5.27.1 stable.

## Verified trainer entry point (scripts/processor_smoke.py → reports/processor_smoke.json)
- Messages: system + user content parts `{"type":"image","image":"<path>"}` + assistant text.
- Call `processor.apply_chat_template(msgs, tokenize=True, return_dict=True)`:
  one `<|image_pad|>` placeholder per image expands via `grid_thw` in token space.
  Woodcut 5-frame record (1024px derivatives): grid [1,36,64]×5 → 2,880 image tokens,
  `pixel_values` [11520, 1536]. **Do not** use the legacy `processor(text=..., images=...)`
  path (re-tokenizes, loses anti-injection guarantee).
- Labels: checkpoint encoder `render_tokens_and_labels` masks system/user/image/think
  scaffolding (-100) and trains assistant content + closing `<|im_end|>`. Verified.
- Token estimate per still: `ceil(w/16)*ceil(h/16)/4` (1920×1080≈2040; 1024×576≈576).

## Sequence-length reality
Complete-code targets are long: woodcut multimodal record ≈123k tokens placeholder-stage
(assistant ≈275k chars / 40 files). The dataset is intentionally untruncated.
The trainer must choose: long-context packing (context is 1M), curriculum by record
length (shorter synthetic/code-understanding first), or per-record caps with the
understanding that capped records no longer teach complete-code generation.
Check `data/hf_export/statistics.json` + char-length distribution before budgeting.

## Updated by independent audit (reports/independent_audit.md, training_strategy.md)
- **Unsloth support**: RESOLVED with primary-source evidence — upstream main
  (3592d51) registers GGUF arch `qwen4exp` (packed training, frozen engram
  hook) and lists `qwen4_moe` for FastVisionModel vision training, with
  mmproj GGUF save handling. Installed-release parity is gated by
  `training/unsloth_probe.py` in the training env. Selected: safetensors +
  FastVisionModel (packed GGUF path is text-only, no vision handling).
- **mmproj GGUF conversion**: llama.cpp `conversion/qwen4exp.py` registers
  `Qwen4MoeForConditionalGeneration`; converter exposes `--mmproj`. Export
  from the SAME merged checkpoint; verify merger hash-identity before any
  stock-mmproj reuse (`training/checkpoint_diff.py`).
- Full fine-tune memory: checkpoint is **113.6GB bf16 measured** (LM+vision+MTP
  ~72.6GB + PLE engram 41.0GB) + AdamW states ⇒ several hundred GB; standard
  Colab GPUs cannot full-FT. LoRA/QLoRA or datacenter hardware required.
  A3B active params cut compute, not memory.
- "Vision trained" may only be claimed for components whose tensors actually change
  (diff `model.visual.*` keys before/after training).
