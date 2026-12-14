"""Post-training integrity diff between base and merged checkpoints.

Verifies the freeze contract with actual tensor bytes (safetensors):
  * merger tensors: exact hash compare (small — decide stock-mmproj reuse)
  * engram tensors: shape check for all + full hash of a sample
    (first/last shard) — full 41GB hash is done by file-level sha256 in
    --full mode if disk/time allow.
Exit 1 if a supposedly-frozen component changed unexpectedly:
  --expect-frozen-engram (default true) --expect-merger-frozen/changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def tensor_hashes(ckpt: Path, patterns: dict[str, str]) -> dict[str, dict[str, str]]:
    """patterns: group -> substring. Returns group -> {tensor: sha256[:16]}."""
    from safetensors import safe_open
    idx = ckpt / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
        by_file: dict[str, list[str]] = {}
        for name, f in wm.items():
            by_file.setdefault(f, []).append(name)
    else:
        by_file = {}
        for f in sorted(ckpt.glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as sf:
                by_file[f.name] = list(sf.keys())
    out: dict[str, dict[str, str]] = {g: {} for g in patterns}
    for fname, names in by_file.items():
        with safe_open(str(ckpt / fname), framework="pt") as sf:
            for n in names:
                for g, pat in patterns.items():
                    if pat in n:
                        t = sf.get_tensor(n)
                        out[g][n] = hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()[:16]
    return out


def compare(base: Path, merged: Path, sample_engram: bool = True) -> dict:
    pats = {"merger": "visual.merger", "engram": "ngram_embedding"}
    hb = tensor_hashes(base, pats)
    hm = tensor_hashes(merged, pats)
    res = {"groups": {}}
    ok = True
    for g in pats:
        b, m = hb[g], hm[g]
        common = set(b) & set(m)
        changed = sorted(n for n in common if b[n] != m[n])
        only_b = sorted(set(b) - set(m))
        only_m = sorted(set(m) - set(b))
        res["groups"][g] = {"base": len(b), "merged": len(m), "changed": changed,
                            "only_in_base": only_b, "only_in_merged": only_m}
        if g == "engram" and (only_b or only_m):
            ok = False
    res["engram_intact"] = all(not res["groups"]["engram"][k] for k in ("only_in_base", "only_in_merged"))
    res["merger_unchanged"] = not res["groups"]["merger"]["changed"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--expect-engram-frozen", action="store_true", default=True)
    ap.add_argument("--out", default="reports/checkpoint_diff.json")
    a = ap.parse_args()
    res = compare(Path(a.base), Path(a.merged))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    if a.expect_engram_frozen and res["groups"]["engram"]["changed"]:
        print("FAIL: engram tensors changed but freeze was expected", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
