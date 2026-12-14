"""Build an imatrix calibration corpus from the SFT dataset.

llama.cpp's llama-imatrix is post-training quantization calibration over
PLAIN TEXT (no image calibration exists in the tooling). We therefore feed
it chat-rendered text (system+user+assistant without image payloads) sampled
across styles/tasks — representative of the deployment distribution
(code-heavy film generation), which generic WikiText calibration is not.

Decision record (reports/training_strategy.md): PTQ + imatrix, NOT QAT.
Unsloth does not offer QAT for this arch (their Dynamic quants are PTQ;
their Gemma-3 QAT comparison shows PTQ matching/beating QAT at equal size),
and llama.cpp has no QAT training path for qwen4exp. Imatrix here only
calibrates activation importance for quantizer decisions; it does not train.

Usage: python training/imatrix_build.py --records data/hf_export/train_raw.jsonl \
         --out calib.txt --max-chars 20000000
Then:  llama-imatrix -m model-BF16.gguf -f calib.txt --output-file imatrix.gguf
       llama-quantize --imatrix imatrix.gguf model-BF16.gguf model-Q4_K_M.gguf Q4_K_M
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lemo_dataset.builders import SYSTEM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", default="calib.txt")
    ap.add_argument("--max-chars", type=int, default=20_000_000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.records, encoding="utf-8") if l.strip()]
    by_style: dict[str, list] = defaultdict(list)
    for r in recs:
        by_style[r["style"]["slug"]].append(r)
    rng = random.Random(a.seed)
    for v in by_style.values():
        rng.shuffle(v)
    styles = sorted(by_style)
    chunks, total = [], 0
    # round-robin across styles for coverage
    idx = 0
    while total < a.max_chars:
        progressed = False
        for s in styles:
            lst = by_style[s]
            if idx >= len(lst):
                continue
            progressed = True
            r = lst[idx]
            text = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                    f"<|im_start|>user\n{r['prompt']['user_request']}<|im_end|>\n"
                    f"<|im_start|>assistant\n{r.get('assistant', '')}<|im_end|>\n")
            if total + len(text) > a.max_chars:
                text = text[:a.max_chars - total]
            chunks.append(text)
            total += len(text)
            if total >= a.max_chars:
                break
        idx += 1
        if not progressed:
            break
    Path(a.out).write_text("".join(chunks), encoding="utf-8")
    print(f"wrote {a.out}: {total} chars (~{total//4} tokens), styles={len(styles)}, records_used={len(chunks)}")
    print("note: llama-imatrix calibrates on text only; image-token activations are not calibrated (tooling limit).")


if __name__ == "__main__":
    main()
