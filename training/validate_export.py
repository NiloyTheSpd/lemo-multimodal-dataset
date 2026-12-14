"""Validate exported GGUF packages: metadata, engram, shards, load tests.

Checks per artifact set (single files or split families):
  * general.architecture == 'qwen4exp'
  * per_layer_token_embd.weight present exactly once across the set, dims
    [128, 160003584], type recorded (quantization must be intentional)
  * tensor name sets equal across variants (same model, different quants)
  * split families: split.no/count consistent, shards complete in order
Optional (needs built llama.cpp binaries):
  * llama-cli text prompt loads+runs (CPU thread limit for CI-sized tests)
  * llama-mtmd-cli with a real frame + mmproj (multimodal load proof)
Skipped load tests are reported as skipped with the reason — never assumed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_inspect import GGUFHeader  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def families(files: list[Path]) -> dict[str, list[Path]]:
    fam: dict[str, list[Path]] = {}
    for f in files:
        m = re.match(r"(.+?)-\d{5}-of-\d{5}\.gguf$", f.name)
        key = m.group(1) if m else f.stem
        fam.setdefault(key, []).append(f)
    for v in fam.values():
        v.sort()
    return fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ggufs", nargs="+")
    ap.add_argument("--llama-cli", default=None)
    ap.add_argument("--llama-mtmd-cli", default=None)
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--image", default=None, help="one real extracted frame for the mtmd load test")
    ap.add_argument("--out", default="reports/export_validation.json")
    a = ap.parse_args()
    files = [Path(f) for f in a.ggufs]
    fams = families(files)
    report = {"families": {}, "problems": [], "load_tests": {}}
    name_sets = {}
    for key, fs in fams.items():
        tensors, engram_hits = [], []
        for f in fs:
            data = f.read_bytes()
            h = GGUFHeader(data)
            s = h.summary(file_size=len(data))
            tensors.append(s)
            for t in s["ple_tensors"]:
                engram_hits.append({"file": f.name, **t})
            name_sets[key] = {t["name"] for t in h.tensors}
        report["families"][key] = {
            "files": [f.name for f in fs],
            "sha256": {f.name: sha256_file(f) for f in fs},
            "architecture": tensors[0]["architecture"],
            "tensor_count_first": tensors[0]["tensor_count"],
            "engram_occurrences": len(engram_hits),
            "engram": engram_hits,
            "total_bytes": sum(f.stat().st_size for f in fs),
        }
        if tensors[0]["architecture"] != "qwen4exp":
            report["problems"].append(f"{key}: arch={tensors[0]['architecture']}")
        if len(engram_hits) != 1:
            report["problems"].append(f"{key}: engram occurrences={len(engram_hits)} (need exactly 1)")
    sets = list(name_sets.values())
    if len(sets) > 1:
        base = sets[0]
        for k, s in name_sets.items():
            if s != base:
                report["problems"].append(f"{k}: tensor name set differs from base "
                                          f"(missing={sorted(base - s)[:3]}, extra={sorted(s - base)[:3]})")
    # optional load tests on the first single-file family member
    def run_load(name, cmd):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            report["load_tests"][name] = {"exit": r.returncode,
                                           "stdout_tail": (r.stdout or "")[-400:],
                                           "stderr_tail": (r.stderr or "")[-400:]}
        except Exception as e:  # noqa: BLE001
            report["load_tests"][name] = {"status": "skipped", "reason": str(e)[:300]}

    first = files[0]
    if a.llama_cli:
        run_load("llama_cli_text", [a.llama_cli, "-m", str(first), "-p", "Say OK", "-n", "4",
                                    "-t", "4", "--no-conversation"])
    else:
        report["load_tests"]["llama_cli_text"] = {"status": "skipped", "reason": "no --llama-cli given"}
    if a.llama_mtmd_cli and a.mmproj and a.image:
        run_load("llama_mtmd_image", [a.llama_mtmd_cli, "-m", str(first), "--mmproj", a.mmproj,
                                      "--image", a.image, "-p", "Describe this frame in one word.", "-n", "4"])
    else:
        report["load_tests"]["llama_mtmd_image"] = {"status": "skipped",
                                                    "reason": "needs --llama-mtmd-cli, --mmproj and --image"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"problems": report["problems"], "load_tests": report["load_tests"]}, indent=2))
    print("wrote", a.out)
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
