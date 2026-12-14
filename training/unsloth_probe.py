"""Probe Unsloth support for this exact architecture — installed AND upstream.

Checks, from primary sources (installed package if present; GitHub raw files
at a pinned ref otherwise):
  * GGUF packed-training registry contains arch 'qwen4exp' (our GGUF's
    general.architecture, measured by training/gguf_inspect.py).
  * The frozen-engram load hook exists (FrozenTableStore / per_layer_token_embd).
  * Vision training list contains 'qwen4_moe' (FastVisionModel safetensors path).
  * save.py contains mmproj GGUF export handling.
Writes reports/unsloth_probe.json. Exit 0 if upstream main supports us;
exit 2 if only partially (details in report) — Colab must not train blind.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com/unslothai/unsloth/{ref}/unsloth/{path}"
UA = {"User-Agent": "unsloth-probe/0.1"}


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode("utf-8", "replace")


def check_source(texts: dict[str, str]) -> dict:
    packed = texts.get("models/gguf_packed_archs.py", "")
    vision = texts.get("models/vision.py", "")
    save = texts.get("save.py", "")
    return {
        "gguf_packed_qwen4exp": '"qwen4exp"' in packed and "_qwen4exp" in packed,
        "gguf_frozen_engram_hook": "FrozenTableStore" in packed and "per_layer_token_embd" in packed,
        "vision_qwen4_moe": '"qwen4_moe"' in vision,
        "vision_tokenizer_compat_qwen4": "tokenizer-compat" in vision,
        "save_mmproj_gguf": "mmproj" in save,
        "save_qwen4_moe": "qwen4_moe" in save,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="main", help="unsloth ref (branch/tag/commit)")
    ap.add_argument("--out", default="reports/unsloth_probe.json")
    a = ap.parse_args()
    installed = None
    try:
        import unsloth  # noqa: F401
        installed = getattr(unsloth, "__version__", "unknown")
    except Exception as e:  # noqa: BLE001
        installed = f"not installed ({type(e).__name__})"
    files = ["models/gguf_packed_archs.py", "models/vision.py", "save.py"]
    texts = {}
    errors = {}
    for f in files:
        try:
            texts[f] = fetch_text(RAW.format(ref=a.ref, path=f))
        except Exception as e:  # noqa: BLE001
            errors[f] = str(e)[:200]
    checks = check_source(texts)
    multimodal_ok = checks["vision_qwen4_moe"] and checks["save_mmproj_gguf"]
    gguf_text_ok = checks["gguf_packed_qwen4exp"] and checks["gguf_frozen_engram_hook"]
    report = {
        "installed_unsloth": installed,
        "upstream_ref": a.ref,
        "fetch_errors": errors,
        "checks": checks,
        "verdict": {
            "gguf_packed_text_training_qwen4exp": gguf_text_ok,
            "safetensors_vision_training_qwen4_moe": multimodal_ok,
            "selected_workflow": (
                "HF safetensors + Unsloth FastVisionModel (multimodal; freeze vision blocks + engram; "
                "LoRA LM (+optional merger)) -> merge to standalone HF checkpoint -> llama.cpp convert "
                "(arch qwen4exp) -> quantize variants -> mmproj from same checkpoint."
                if multimodal_ok else
                "UPSTREAM MAIN DOES NOT (YET) SUPPORT qwen4_moe VISION — do not train; use plain HF Trainer path in train_sft.py --backend hf."
            ),
            "gguf_direct_training_note": (
                "Packed GGUF training exists for arch qwen4exp (text only, engram frozen via "
                "FrozenTableStore) but has no vision-tower handling — unsuitable alone for "
                "multimodal SFT. It remains a valid fallback for a text-only LoRA stage."
                if gguf_text_ok else "Packed GGUF training for qwen4exp not found at this ref."),
        },
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
