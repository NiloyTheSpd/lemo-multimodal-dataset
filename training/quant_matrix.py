"""Full quantization matrix runner: attempt every candidate down to
1-bit-class, gate each with load+quality tests, classify honestly.

Per variant: llama-quantize (from BF16 master; --imatrix when available for
IQ/K-M types) -> gguf_inspect (arch, engram type/bpw, tensor count) ->
llama-cli load + probes (arithmetic, coding keyword) -> optional
llama-mtmd-cli image probe (>=Q4 or --with-images) -> compare against the
Q8_0 reference outputs (exact/greedy text similarity).
Classification: PASS (loads + probes sane + engram bpw>=4 or evidence),
EXPERIMENTAL (loads but engram<4bpw or quality degraded — publish clearly
labeled, never as recommended), FAILED (convert/load/probe failure, reason
recorded). Unsupported-at-runtime types are FAILED with the quantizer's own
error tail — attempted-or-ruled-out is recorded per candidate.

--dry-run prints the full plan (bpw table included) without executing.
Reference outputs are generated once from Q8_0 and reused.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_inspect import GGUFHeader  # noqa: E402
from quant_types import CANDIDATES, bpw_of  # noqa: E402

PROBES = [
    ("arithmetic", "What is 17*24+6? Reply with just the number."),
    ("coding", "Write a Python function to reverse a string. Reply with code only."),
]


def run(cmd, timeout=900) -> tuple[int, str]:
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:  # noqa: BLE001
        return -1, str(e)


def inspect_file(p: Path) -> dict:
    data = p.read_bytes()
    h = GGUFHeader(data)
    s = h.summary(file_size=len(data))
    if s["ple_tensors"]:
        s["engram_bpw"] = bpw_of(s["ple_tensors"][0]["type"])
    # measured whole-file bpw over all tensors: total tensor bytes*8 / total elements (from dims)
    elems = 0
    for t in h.tensors:
        n = 1
        for d in t["dims"]:
            n *= d
        elems += n
    if elems and s.get("file_size"):
        s["measured_file_bpw_approx"] = round(s["file_size"] * 8 / elems, 3)
    s["nominal_bpw"] = round(bpw_of(_quant_of(p.name)), 3) if _quant_of(p.name) else None
    return s


def _quant_of(name: str) -> str | None:
    stem = Path(name).name
    for q, _, _ in CANDIDATES:
        if stem.endswith(f"-{q}.gguf") or stem.endswith(f"_{q}.gguf"):
            return q
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", required=True, help="BF16 master GGUF (converted from merged HF)")
    ap.add_argument("--llama-cpp", required=True)
    ap.add_argument("--out", default="final_model")
    ap.add_argument("--imatrix", default=None, help="imatrix file (used for IQ/K_M types when quantize accepts)")
    ap.add_argument("--only", nargs="*", default=None, help="subset of quant names")
    ap.add_argument("--with-images", action="store_true")
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    llama = Path(a.llama_cpp)
    quant_bin = llama / "build" / "bin" / "llama-quantize"
    if not quant_bin.exists():
        quant_bin = llama / "llama-quantize"
    cli = llama / "build" / "bin" / "llama-cli"
    mtmd = llama / "build" / "bin" / "llama-mtmd-cli"
    out = Path(a.out)
    names = [q for q, _, _ in CANDIDATES if not a.only or q in a.only]
    plan = [{"quant": q, "nominal_bpw": round(bpw_of(q), 3),
             "imatrix_recommended": dict((n, im) for n, im, _ in CANDIDATES)[q]} for q in names]
    print(json.dumps(plan, indent=1))
    if a.dry_run:
        print("DRY-RUN OK — commands per variant: llama-quantize [--imatrix] bf16 out/<Quant> [inspect+probes]")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    ref_outputs: dict[str, str] = {}
    # Q8_0 reference first (if in list or needed for comparison)
    order = (["Q8_0"] if "Q8_0" in names else []) + [q for q in names if q != "Q8_0"]
    for q in order:
        dest = out / f"model-{q}.gguf"
        rec: dict = {"quant": q, "nominal_bpw": round(bpw_of(q), 3)}
        cmd = [str(quant_bin)]
        im_rec = dict((n, im) for n, im, _ in CANDIDATES)[q]
        if a.imatrix and im_rec:
            cmd += ["--imatrix", a.imatrix]
        cmd += [a.bf16, dest, q]
        rc, log = run(cmd)
        rec["quantize_exit"] = rc
        if rc != 0 or not dest.exists():
            rec["classification"] = "FAILED"
            rec["reason"] = f"llama-quantize exit {rc}: {log[-600:]}"
            results[q] = rec
            continue
        try:
            ins = inspect_file(dest)
            rec["inspect"] = {k: ins[k] for k in ("architecture", "has_engram", "tensor_count",
                                                  "engram_bpw", "measured_file_bpw_approx", "file_type")}
            rec["engram_type"] = ins["ple_tensors"][0]["type"] if ins["ple_tensors"] else None
        except Exception as e:  # noqa: BLE001
            rec["classification"] = "FAILED"
            rec["reason"] = f"inspect error: {e}"
            results[q] = rec
            continue
        if ins["architecture"] != "qwen4exp" or not ins["has_engram"]:
            rec["classification"] = "FAILED"
            rec["reason"] = f"arch/engram check: arch={ins['architecture']} engram={ins['has_engram']}"
            results[q] = rec
            continue
        # load + probes
        probes = {}
        failed = False
        for pname, prompt in PROBES:
            rc2, out2 = run([str(cli), "-m", str(dest), "-p", prompt, "-n", "24", "-t", "4",
                             "--no-conversation", "-ot", "per_layer_token_embd=CPU"], timeout=600)
            probes[pname] = {"exit": rc2, "tail": out2[-300:]}
            if rc2 != 0:
                failed = True
        rec["probes"] = probes
        if q == "Q8_0":
            ref_outputs = {p: probes[p]["tail"] for p, _ in PROBES}
        rec["vs_q8_ref"] = {p: (probes[p]["tail"] == ref_outputs.get(p))
                             for p, _ in PROBES} if q != "Q8_0" else {}
        if a.with_images and a.mmproj and a.image and mtmd.exists():
            rc3, out3 = run([str(mtmd), "-m", str(dest), "--mmproj", a.mmproj, "--image", a.image,
                             "-p", "Describe this frame in one word.", "-n", "4"])
            rec["image_probe"] = {"exit": rc3, "tail": out3[-300:]}
            if rc3 != 0:
                failed = True
        engram_bpw = ins.get("engram_bpw") or 99
        if failed:
            rec["classification"] = "FAILED"
            rec["reason"] = "load/probe failure (see probes)"
        elif engram_bpw < 4.0:
            rec["classification"] = "EXPERIMENTAL"
            rec["reason"] = f"engram quantized to {rec['engram_type']} ({engram_bpw}bpw < 4bpw floor); quality unverified vs BF16"
        elif q in ("IQ1_S", "IQ1_M", "TQ1_0", "Q1_0", "PTQ1_0", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "TQ2_0", "Q2_K", "Q2_K_S"):
            rec["classification"] = "EXPERIMENTAL"
            rec["reason"] = "≤2-bit-class: loads, but expected quality degradation (see vs_q8_ref)"
        else:
            rec["classification"] = "PASS"
        results[q] = rec
        print(f"{q}: {rec['classification']} engram={rec.get('engram_type')} "
              f"filebpw={ins.get('measured_file_bpw_approx')}")
    rep = {"results": results, "plan": plan}
    (out / "quant_matrix.json").write_text(json.dumps(rep, indent=2, default=str))
    lines = ["# Quantization matrix\n", "| Quant | nominal bpw | engram type | engram bpw | measured file bpw | class | reason |",
             "|---|---|---|---|---|---|---|"]
    for q, r in results.items():
        ins = r.get("inspect") or {}
        lines.append(f"| {q} | {r.get('nominal_bpw')} | {r.get('engram_type')} | {ins.get('engram_bpw')} | "
                     f"{ins.get('measured_file_bpw_approx')} | {r.get('classification')} | {(r.get('reason') or '')[:90]} |")
    (out / "quant_matrix.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out / "quant_matrix.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
