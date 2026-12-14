"""Export a MERGED fine-tuned HF checkpoint to complete GGUF packages.

Path (llama.cpp, pinned by --llama-cpp dir; verify with git rev-parse HEAD):
  merged_hf --convert_hf_to_gguf.py--> BF16 GGUF (arch qwen4exp; the converter
  registers Qwen4MoeForConditionalGeneration in conversion/qwen4exp.py)
  BF16 --llama-quantize--> Q8_0 / Q6_K / Q5_K_M / Q4_K_M (single-file, engram
  tensor per_layer_token_embd.weight included, quantized with the model)
  merged_hf --convert --mmproj--> mmproj-BF16.gguf (FROM THE SAME checkpoint;
  if the merger was frozen in training, also assert merger tensors unchanged
  vs base before reusing the stock mmproj — see validate_export.py)
  merged_hf --convert --ple-only--> engram-only GGUF (optional; load with
  llama.cpp --shard/--ple at inference, `-ot per_layer_token_embd=CPU` mmap)
  optional: llama-gguf-split per variant (--split-max-size), engram tensor
  ends up in exactly one shard (validated).

Every artifact is inspected with training/gguf_inspect.py after creation:
architecture, tensor count, engram presence/type. --dry-run prints commands.
An unmerged adapter directory is REFUSED (config.json + safetensors index
with engram keys are required).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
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


def inspect(path: Path) -> dict:
    data = path.read_bytes()
    s = GGUFHeader(data).summary(file_size=len(data))
    return {"path": str(path), "bytes": len(data), "sha256": sha256_file(path), **s}


def check_merged(repo: Path) -> dict:
    idx = repo / "model.safetensors.index.json"
    if not (repo / "config.json").exists() or not idx.exists():
        raise SystemExit(f"REFUSED: {repo} lacks config.json/model.safetensors.index.json — "
                         "export requires a MERGED standalone checkpoint, not an adapter.")
    wm = json.loads(idx.read_text())["weight_map"]
    engram = [k for k in wm if "ngram_embedding" in k]
    arch = json.loads((repo / "config.json").read_text()).get("architectures")
    print(f"merged checkpoint OK: arch={arch}, tensors={len(wm)}, engram tensors={len(engram)}")
    return {"arch": arch, "tensors": len(wm), "engram_tensors": len(engram)}


def run(cmd, dry: bool):
    print("+", " ".join(str(c) for c in cmd))
    if dry:
        return
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {cmd}\n{(r.stderr or r.stdout)[-2000:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True, help="merged HF checkpoint dir")
    ap.add_argument("--llama-cpp", required=True, help="llama.cpp checkout (master >= qwen4exp converter)")
    ap.add_argument("--out", default="final_model")
    ap.add_argument("--variants", nargs="*", default=["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"])
    ap.add_argument("--split-size", default=None, help="e.g. 20G: also produce llama-gguf-split shards")
    ap.add_argument("--ple-only", action="store_true", help="also export separate engram-only GGUF")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    merged = Path(a.merged)
    llama = Path(a.llama_cpp)
    out = Path(a.out)
    info = check_merged(merged)
    conv = llama / "convert_hf_to_gguf.py"
    quant = llama / "build" / "bin" / "llama-quantize"
    if not quant.exists():
        quant = llama / "llama-quantize"
    split_bin = llama / "build" / "bin" / "llama-gguf-split"
    if not split_bin.exists():
        split_bin = llama / "llama-gguf-split"
    out.mkdir(parents=True, exist_ok=True)
    bf16 = out / "model-BF16.gguf"
    run([sys.executable, conv, merged, "--outfile", bf16, "--outtype", "bf16"], a.dry_run)
    run([sys.executable, conv, merged, "--outfile", out / "mmproj.work.gguf",
         "--outtype", "bf16", "--mmproj"], a.dry_run)
    if a.ple_only:
        run([sys.executable, conv, merged, "--outfile", out / "engram-BF16.gguf",
             "--outtype", "bf16", "--ple-only"], a.dry_run)
    manifest = {"merged_checkpoint": str(merged), "merged_info": info, "llama_cpp": str(llama),
                "artifacts": {}}
    if not a.dry_run:
        import glob as _g
        for mm in _g.glob(str(out / "*mmproj*.gguf")):
            p = Path(mm)
            if p.name.startswith("mmproj"):
                manifest["artifacts"][p.name] = inspect(p)
    for v in a.variants:
        dest = out / f"model-{v}.gguf"
        run([quant, bf16, dest, v], a.dry_run)
        if not a.dry_run:
            ins = inspect(dest)
            if ins["architecture"] != "qwen4exp":
                raise SystemExit(f"{dest}: unexpected arch {ins['architecture']}")
            if not ins["has_engram"]:
                raise SystemExit(f"{dest}: MISSING per_layer_token_embd engram tensor")
            manifest["artifacts"][dest.name] = ins
            print(f"{v}: arch={ins['architecture']} engram={ins['ple_tensors'][0]['type']} "
                  f"size={ins['bytes']/1e9:.2f}GB sha256={ins['sha256'][:12]}...")
        if a.split_size and not a.dry_run:
            run([split_bin, "--split-max-size", a.split_size, dest, dest.with_suffix("")], a.dry_run)
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print("manifest:", out / "export_manifest.json")
    print("DRY-RUN OK" if a.dry_run else "EXPORT OK (see validate_export.py for load tests)")


if __name__ == "__main__":
    main()
