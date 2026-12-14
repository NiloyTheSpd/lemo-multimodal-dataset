"""Supported quantization candidates for qwen4exp + exact bits-per-weight.

Source of truth: llama.cpp tools/quantize/quantize.cpp type table (fetched
2026-12-15) and gguf-py's GGML_QUANT_SIZES (block_size, type_size) ->
bpw = type_size*8/block_size. NOTE: bpw here is the QUANTIZED TENSOR's
nominal rate; whole-file average bpw is lower/higher mixed with scales and
non-quantized tensors — quant_matrix.py reports both (tensor-type bpw and
measured file-bytes/elements). IQ1_S = 1.56bpw, IQ1_M = 1.75, TQ1_0 = 1.69,
Q1_0 = 1.125: "1-bit-class" is NOT literal 1 bit/weight.

Engram rule (evidence-based): Unsloth packaging keeps engram at IQ4_NL
(11.52GB) for ≤4-bit tiers, Q5_1 for 5-bit, Q8_0 for 6/8-bit. Stock
llama-quantize may quantize per_layer_token_embd with the file type;
quant_matrix flags any variant whose engram bpw < 4.0 as EXPERIMENTAL
unless load+quality tests pass against the Q8_0 reference.
"""
from __future__ import annotations

# (name, ftype-is-imatrix-recommended, notes)
CANDIDATES: list[tuple[str, bool, str]] = [
    ("Q8_0", False, "reference (8.5bpw tensor); engram Q8_0"),
    ("Q6_K", False, "engram Q8_0 in Unsloth packaging"),
    ("Q5_K_M", False, "engram Q5_1-class"),
    ("Q5_K_S", False, ""),
    ("Q4_K_M", True, "imatrix recommended; engram IQ4_NL-class floor"),
    ("Q4_K_S", True, ""),
    ("IQ4_NL", True, ""),
    ("IQ4_XS", True, ""),
    ("Q4_0", True, ""),
    ("Q4_1", True, ""),
    ("Q3_K_M", True, ""),
    ("Q3_K_S", True, ""),
    ("IQ3_XXS", True, ""),
    ("IQ3_XS", True, ""),
    ("IQ3_S", True, ""),
    ("IQ3_M", True, ""),
    ("Q2_K", True, "quality drops sharply; looping risk"),
    ("Q2_K_S", True, ""),
    ("IQ2_XXS", True, "experimental; Unsloth: divergence collapse <UD-Q2_K_XL"),
    ("IQ2_XS", True, "experimental"),
    ("IQ2_S", True, "experimental"),
    ("IQ2_M", True, "experimental"),
    ("TQ2_0", True, "ternary 2-bit-class"),
    ("IQ1_S", True, "1.56bpw — experimental only"),
    ("IQ1_M", True, "1.75bpw — experimental only"),
    ("TQ1_0", True, "1.69bpw ternary — experimental only"),
    ("Q1_0", True, "1.125bpw — experimental; expect failure gates"),
    ("PTQ1_0", True, "1.75bpw ternary group128 — experimental; if quantize accepts"),
]

_FALLBACK_BPW = {  # used only if gguf-py unavailable (nominal tensor bpw)
    "Q8_0": 8.5, "Q6_K": 6.56, "Q5_K_M": 5.69, "Q5_K_S": 5.5, "Q4_K_M": 4.78,
    "Q4_K_S": 4.5, "Q4_0": 4.5, "Q4_1": 5.0, "Q3_K_M": 3.91, "Q3_K_S": 3.5,
    "Q2_K": 2.63, "Q2_K_S": 2.5, "IQ4_NL": 4.5, "IQ4_XS": 4.25, "IQ3_XXS": 3.06,
    "IQ3_XS": 3.25, "IQ3_S": 3.5, "IQ3_M": 3.7, "IQ2_XXS": 2.06, "IQ2_XS": 2.25,
    "IQ2_S": 2.5, "IQ2_M": 2.7, "IQ1_S": 1.56, "IQ1_M": 1.75, "TQ1_0": 1.69,
    "TQ2_0": 2.06, "Q1_0": 1.125, "PTQ1_0": 1.75, "F16": 16.0, "BF16": 16.0,
    "F32": 32.0,
}


def bpw_of(name: str) -> float:
    try:
        from gguf.constants import GGMLQuantizationType
        from gguf.quants import GGML_QUANT_SIZES
        t = GGMLQuantizationType[name]
        block_size, type_size = GGML_QUANT_SIZES[t]
        return type_size * 8.0 / block_size
    except Exception:
        return _FALLBACK_BPW.get(name, float("nan"))


def candidate_table() -> list[dict]:
    return [{"quant": n, "imatrix_recommended": im, "nominal_bpw": round(bpw_of(n), 3),
             "notes": notes} for n, im, notes in CANDIDATES]
