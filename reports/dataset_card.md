# Lemo-Opuscar Multimodal SFT Dataset — Card

- Source: lemomo-ai/lemo-opuscar @ `None` (99 styles)
- Records: 1386 total (see statistics.json); multimodal: 990
- Frames: full original films at 1 FPS with timestamps (see manifests/<slug>.frames.json)
- Tasks: original_reconstruction, multimodal_visual_reconstruction, style_understanding,
  timeline_understanding, code_understanding, style_transfer_new_subject,
  synthetic_new_subject, synthetic_mutation
- Format: HF chat JSONL for Qwen4VLProcessor (real image parts); raw JSONL canonical.
- Validation: L0 static all records; L1 one-session browser determinism per style
  (upstream still.mjs primitives); L2 source-vs-render MSE sampled (see records).
  Known: released films diverge from current repo code at some timestamps for some
  styles (L2 evidence preserved per record).
- Licenses: code MIT, docs CC-BY-NC 4.0, films CC-BY 4.0 with exclusions
  (6 TTS voices, Clawd, third-party marks) — see reports/dataset_audit.md per-file audit.
- Splits: grouped by demo lineage 90/5/5 (no leakage of a demo's records across splits).
- Not included: any model training. Target-model compatibility: reports/model_compatibility.md
  (Unsloth status UNVERIFIED; safetensors is the training checkpoint, GGUF is inference-only).
