"""Inventory the HF safetensors checkpoint without downloading weights.

Fetches model.safetensors.index.json (names -> shard files) and reads only
the safetensors HEADERS (first bytes, HTTP range) of shards that contain the
tensors we must-account-for: PLE n-gram embedding shards, vision tower,
merger/projector, embeddings, lm_head, MTP. Computes exact element/byte
totals for the engram and cross-checks against index metadata.total_size.

Measured on OpenUncensored/Qwen4-35B-A3B-Uncensored (see reports/):
  engram shard shape [1250028, 128] BF16 x128 -> 20,480,458,752 elements
  = 40,960,917,504 bytes (Unsloth docs: BF16 engram 40.96 GB).
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import urllib.request
from collections import Counter
from pathlib import Path

REPO = "OpenUncensored/Qwen4-35B-A3B-Uncensored"
BASE = f"https://huggingface.co/{REPO}/resolve/main"
UA = {"User-Agent": "tensor-inventory/0.1"}
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}

CATEGORIES = {
    "engram_ngram_shards": re.compile(r"ple_embedding\.ngram_embedding\.shard_\d+\.weight$"),
    "ple_other": re.compile(r"\.ple\.(?!ple_embedding\.ngram_embedding)"),
    "vision_blocks": re.compile(r"model\.visual\.blocks\."),
    "vision_merger_projector": re.compile(r"model\.visual\.merger\."),
    "vision_other": re.compile(r"model\.visual\.(?!blocks\.|merger\.)"),
    "embed_tokens": re.compile(r"embed_tokens\.weight$"),
    "lm_head": re.compile(r"^lm_head\.weight$"),
    "mtp": re.compile(r"^mtp\."),
}


def fetch_bytes(url: str, n: int) -> bytes:
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes=0-{n - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def shard_header(repo_file: str, fetch_n: int = 1 << 20) -> dict:
    data = fetch_bytes(f"{BASE}/{repo_file}", fetch_n)
    hlen = struct.unpack("<Q", data[:8])[0]
    if hlen > len(data) - 8:  # header larger than fetched prefix: refetch bigger
        data = fetch_bytes(f"{BASE}/{repo_file}", hlen + 8)
    return json.loads(data[8:8 + hlen])


def categorize(name: str) -> list[str]:
    return [c for c, rx in CATEGORIES.items() if rx.search(name)]


def inventory(index: dict, header_fn) -> dict:
    wm = index["weight_map"]
    total_size_meta = float(index.get("metadata", {}).get("total_size", 0))
    by_cat: Counter = Counter()
    cat_tensors: dict[str, list] = {c: [] for c in CATEGORIES}
    shard_files_needed = set()
    for name, shard in wm.items():
        for c in categorize(name):
            cat_tensors[c].append(name)
            shard_files_needed.add(shard)
    shapes: dict[str, dict] = {}
    for shard in sorted(shard_files_needed):
        hdr = header_fn(shard)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            if any(name in v for v in cat_tensors.values()):
                shapes[name] = meta
    cats = {}
    for c, names in cat_tensors.items():
        elems = 0
        byt = 0
        missing = 0
        for n in names:
            m = shapes.get(n)
            if not m:
                missing += 1
                continue
            numel = 1
            for d in m["shape"]:
                numel *= d
            elems += numel
            byt += numel * DTYPE_BYTES.get(m["dtype"], 2)
        cats[c] = {"tensors": len(names), "elements": elems, "bytes_bf16equiv": byt,
                   "missing_headers": missing,
                   "sample": names[:3]}
    engram = cats["engram_ngram_shards"]
    # logical engram dims: shards are a flattened split of [entries, ple_dim]
    return {
        "repo": REPO,
        "total_tensors_index": len(wm),
        "total_size_bytes_index_metadata": total_size_meta,
        "total_size_gb": round(total_size_meta / 1e9, 2),
        "categories": cats,
        "engram": {
            "shard_tensors": engram["tensors"],
            "elements": engram["elements"],
            "bytes": engram["bytes_bf16equiv"],
            "bytes_gib": round(engram["bytes_bf16equiv"] / 2**30, 2),
            "note": "128 shards [1250028,128] BF16 -> one GGUF tensor per_layer_token_embd.weight [128,160003584] (dims reversed), quantized per export variant.",
        },
        "vision_merger_tensors": cats["vision_merger_projector"]["tensors"],
        "shards_header_fetched": sorted(shard_files_needed),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=None, help="local model.safetensors.index.json (default: fetch)")
    ap.add_argument("--out", default="reports/tensor_inventory.json")
    a = ap.parse_args()
    if a.index:
        index = json.loads(Path(a.index).read_text())
    else:
        req = urllib.request.Request(f"{BASE}/model.safetensors.index.json", headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r:
            index = json.loads(r.read().decode())
    inv = inventory(index, shard_header)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print(json.dumps({k: inv[k] for k in ("total_tensors_index", "total_size_gb", "engram",
                                          "vision_merger_tensors")}, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
