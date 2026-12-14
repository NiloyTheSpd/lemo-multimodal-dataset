"""Integrity check of the HF export: image payloads exist/open, splits have
no lineage leakage, code records contain the render(t) contract, timeline
frames are chronological. Exit 1 on hard failures."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", default="data/hf_export")
    a = ap.parse_args()
    root = Path(a.export_dir)
    problems = []
    lineage_split = {}
    stats = Counter()
    token_estimates = []
    for split in ("train", "validation", "test"):
        raw_p = root / f"{split}_raw.jsonl"
        hf_p = root / f"{split}.jsonl"
        if not raw_p.exists():
            continue
        raws = [json.loads(l) for l in raw_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        hfs = [json.loads(l) for l in hf_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(raws) != len(hfs):
            problems.append(f"{split}: raw {len(raws)} != hf {len(hfs)} lines")
        for r, h in zip(raws, hfs):
            stats["records"] += 1
            lin = r.get("lineage", "")
            if lin in lineage_split and lineage_split[lin] != split:
                problems.append(f"lineage leakage: {lin} in {lineage_split[lin]} and {split}")
            lineage_split[lin] = split
            imgs = [p for p in h.get("images", [])]
            parts = h["messages"][1]["content"] if len(h["messages"]) > 1 else []
            n_img_parts = sum(1 for p in parts if isinstance(p, dict) and p.get("type") == "image")
            if r.get("visual_inputs") and n_img_parts != len(r["visual_inputs"]):
                problems.append(f"{r['id']}: image parts {n_img_parts} != visuals {len(r['visual_inputs'])}")
            if r.get("visual_inputs"):
                stats["multimodal"] += 1
            for pth in imgs:
                if not Path(pth).exists():
                    problems.append(f"{r['id']}: missing image {pth}")
                    continue
                try:
                    with Image.open(pth) as im:
                        im.verify()
                except Exception as e:  # noqa: BLE001
                    problems.append(f"{r['id']}: unreadable image {pth}: {e}")
            toks = 0
            for v in r.get("visual_inputs", []):
                pth = Path("data") / v["image_path"]
                if pth.exists():
                    with Image.open(pth) as im:
                        w, hgt = im.size
                    toks += ((w + 15) // 16) * ((hgt + 15) // 16) // 4
            token_estimates.append(toks)
            if r.get("code_files"):
                if "window.render" not in (r.get("assistant") or "") and "render" not in (r.get("assistant") or ""):
                    problems.append(f"{r['id']}: assistant lacks render(t) code")
            if r["task_type"] == "timeline_understanding":
                ts = [v["timestamp_sec"] for v in r.get("visual_inputs", [])]
                if ts != sorted(ts):
                    problems.append(f"{r['id']}: timeline frames not chronological")
    print("records:", stats["records"], "multimodal:", stats["multimodal"])
    if token_estimates:
        nz = [t for t in token_estimates if t]
        print(f"image tokens per multimodal record: min={min(nz)} max={max(nz)} mean={sum(nz)//len(nz)}")
    if problems:
        print(f"PROBLEMS ({len(problems)}):")
        for p in problems[:30]:
            print(" -", p)
        sys.exit(1)
    print("EXPORT-OK")


if __name__ == "__main__":
    main()
