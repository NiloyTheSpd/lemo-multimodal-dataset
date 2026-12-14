"""Publish artifacts to Hugging Face as the permanent canonical storage.

Security: token comes from Colab Secrets (`HF_TOKEN` via
google.colab.userdata) or HF_TOKEN env — never hardcode, never print.
Repos are created PRIVATE by default. Layout (separate repos):
  1. <user>/<prefix>-merged-hf      merged standalone HF checkpoint (versioned dirs)
  2. <user>/<prefix>-GGUF           quantization releases + mmproj + engram + SHA256SUMS
  3. <user>/<prefix>-dataset        dataset+metadata (ONLY if licensing permits;
                                    docs are CC-BY-NC — check before public)
Uploads are resumable (huggingface_hub upload_folder); verification compares
local sha256 against the Hub LFS sha256 (siblings[].lfs.sha256 via blobs API)
and file sizes. A local checkpoint is never deleted by this tool; deletion is
out of scope by design (operator-only, manual).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def get_token() -> str | None:
    try:
        from google.colab import userdata  # type: ignore
        return userdata.get("HF_TOKEN")
    except Exception:
        return os.environ.get("HF_TOKEN")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def write_sha256sums(folder: Path, out_name: str = "SHA256SUMS") -> Path:
    lines = []
    for p in sorted(folder.glob("*.gguf")) + sorted(folder.glob("*-of-*.gguf")):
        lines.append(f"{sha256_file(p)}  {p.name}")
    # also include non-gguf artifacts of interest
    for name in ["model-BF16.gguf"]:
        p = folder / name
        if p.exists() and all(not l.endswith(name) for l in lines):
            lines.append(f"{sha256_file(p)}  {name}")
    out = folder / out_name
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def verify_remote(api, repo_id: str, repo_type: str, local_dir: Path) -> dict:
    """Compare local files vs Hub LFS sha256/size. Files absent remotely are
    reported, not silently assumed uploaded."""
    info = api.model_info(repo_id, repo_type=repo_type, blobs=True)
    remote = {}
    for s in getattr(info, "siblings", []) or []:
        lfs = getattr(s, "lfs", None)
        remote[s.rfilename] = {"sha256": getattr(lfs, "sha256", None),
                               "size": getattr(s, "size", None)}
    rows = []
    ok = True
    for p in sorted(local_dir.rglob("*")):
        if not p.is_file() or ".cache" in p.parts:
            continue
        rel = p.relative_to(local_dir).as_posix()
        r = remote.get(rel)
        local_sha = sha256_file(p)
        if r is None:
            rows.append({"file": rel, "status": "missing_remote", "local_sha256": local_sha})
            ok = False
        elif r["sha256"] and r["sha256"] != local_sha:
            rows.append({"file": rel, "status": "sha_mismatch", "local_sha256": local_sha,
                         "remote_sha256": r["sha256"]})
            ok = False
        elif r["size"] is not None and r["size"] != p.stat().st_size:
            rows.append({"file": rel, "status": "size_mismatch", "local": p.stat().st_size,
                         "remote": r["size"]})
            ok = False
        else:
            rows.append({"file": rel, "status": "verified", "local_sha256": local_sha})
    return {"ok": ok, "files": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dir", required=True)
    ap.add_argument("--repo-id", required=True, help="owner/name (created private if missing)")
    ap.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    ap.add_argument("--private", action="store_true", default=True)
    ap.add_argument("--public", dest="private", action="store_false")
    ap.add_argument("--commit-message", default="upload artifacts")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--out", default="reports/hf_publish.json")
    a = ap.parse_args()
    token = get_token()
    if not token:
        raise SystemExit("no HF token: set Colab Secret HF_TOKEN or env HF_TOKEN (never hardcode)")
    from huggingface_hub import HfApi, login
    login(token=token, add_to_git_credential=False)
    api = HfApi(token=token)
    local = Path(a.local_dir)
    # quota/disk preflight (reported, not enforced silently)
    free = shutil_disk_free(local if local.exists() else Path("."))
    print(f"local free disk: {free/1e9:.1f} GB")
    if not a.verify_only:
        api.create_repo(a.repo_id, repo_type=a.repo_type, private=a.private, exist_ok=True)
        write_sha256sums(local)
        api.upload_folder(folder_path=str(local), repo_id=a.repo_id, repo_type=a.repo_type,
                          commit_message=a.commit_message, allow_patterns=["**/*"])
        print(f"uploaded -> https://huggingface.co/{a.repo_id}")
    result = verify_remote(api, a.repo_id, a.repo_type, local)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"repo": a.repo_id, "verify": result}, indent=2), encoding="utf-8")
    print("verified:", result["ok"], f"({sum(1 for r in result['files'] if r['status']=='verified')}/{len(result['files'])} files)")
    return 0 if result["ok"] else 1


def shutil_disk_free(p: Path) -> int:
    import shutil
    return shutil.disk_usage(p).free


if __name__ == "__main__":
    raise SystemExit(main())
