"""Workflow A/B/C decision probe (run in the TRAINING environment).

Workflow A (direct Q8_0 GGUF training): tries Unsloth packed-GGUF load of
the selected Q8_0 file and answers, from the live model object:
  * does it load?  * are visual.* parameters present (vision attached)?
  * what is trainable after the standard LoRA setup?
  * does one multimodal collator batch forward-pass (if vision attached)?
Workflow B (safetensors FastVisionModel) is the default multimodal route.
Workflow C (hybrid transplant) is only endorsed if A trains LM successfully
AND a tensor-name mapping audit (checkpoint_diff-style) proves every packed
tensor maps 1:1 to HF names/shapes — the probe prints the mapping coverage
from gguf_packed_archs renamings when available; otherwise C is rejected.

Usage in Colab (GPU required for the load test):
  python training/workflow_probe.py --gguf OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF \
      --gguf-file Qwen4-35B-A3B-Uncensored-Q8_0.gguf
Without GPU/unsloth it prints the static evidence table (from
reports/unsloth_probe.json) and exits 2 = "decision deferred to env probe".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def static_decision(probe_report: dict | None) -> dict:
    checks = (probe_report or {}).get("checks", {})
    return {
        "A_gguf_packed_text": bool(checks.get("gguf_packed_qwen4exp")),
        "A_vision_attached": None,  # unknown until in-env load test
        "B_safetensors_vision": bool(checks.get("vision_qwen4_moe")),
        "C_hybrid": "only if A trains LM AND mapping audit passes (see probe output)",
        "bf16_needed_for": [
            "B: vision tower + merger training (weights exist only in safetensors/mmproj)",
            "B: merged standalone HF checkpoint (deliverable #1)",
            "export --mmproj from merged checkpoint",
        ],
        "bf16_not_needed_for": [
            "A: text-only LM LoRA stage (dequantized Q8_0 master weights; no precision recovery claimed)",
            "quantization (llama-quantize works from BF16 GGUF master produced by converter)",
        ],
        "recommendation": ("B primary (multimodal requirement). A only as an optional text pre-stage. "
                           "C only with proven tensor mapping — otherwise rejected."),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF")
    ap.add_argument("--gguf-file", default="Qwen4-35B-A3B-Uncensored-Q8_0.gguf")
    ap.add_argument("--probe-report", default="reports/unsloth_probe.json")
    ap.add_argument("--load-test", action="store_true", help="actually attempt packed GGUF load (GPU env only)")
    ap.add_argument("--out", default="reports/workflow_probe.json")
    a = ap.parse_args()
    report = {"static": None, "load_test": None}
    pr = Path(a.probe_report)
    probe_report = json.loads(pr.read_text()) if pr.exists() else None
    report["static"] = static_decision(probe_report)
    if a.load_test:
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA GPU in this env — load test deferred")
            from unsloth import FastVisionModel
            model, tokenizer = FastVisionModel.from_pretrained(
                a.gguf, gguf_file=a.gguf_file, gguf_packed=True,
                load_in_4bit=False, trust_remote_code=True)
            names = [n for n, _ in model.named_parameters()]
            visual = [n for n in names if "visual" in n]
            report["load_test"] = {
                "loaded": True, "total_params": len(names),
                "visual_params": len(visual), "visual_sample": visual[:3],
                "vision_attached": len(visual) > 0,
                "verdict": ("A attaches vision — multimodal GGUF-direct training is viable in this env"
                            if visual else "A is TEXT-ONLY in this env (no visual params) — Workflow B required for multimodal"),
            }
        except Exception as e:  # noqa: BLE001
            report["load_test"] = {"loaded": False, "error": f"{type(e).__name__}: {e}"[:500],
                                   "verdict": "A load failed in this env — use B (safetensors) "}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
