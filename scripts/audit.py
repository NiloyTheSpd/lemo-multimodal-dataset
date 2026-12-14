"""Final audit + dataset card from manifests and the upstream repo.

Accounts for EVERY catalog style: inclusion status, film tier, frame count vs
duration, validation tiers, record counts, and per-file license classification
(LICENSE rules + REUSE.toml overrides) with research/commercial eligibility.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lemo_dataset.config import paths_for
from lemo_dataset.extract import discover_styles
from lemo_dataset.provenance import (VOICE_EXCLUDED_SLUGS, apply_reuse_overrides,
                                     classify_path, load_reuse_overrides)


def audit(paths, repo):
    catalog = discover_styles(repo)
    overrides = load_reuse_overrides(repo)
    manifest = {}
    mf = paths.manifests / "dataset_manifest.json"
    if mf.exists():
        manifest = json.loads(mf.read_text(encoding="utf-8")).get("styles", {})
    rows = []
    license_counter = Counter()
    commercial_excluded = Counter()
    for entry in catalog:
        slug = entry["slug"]
        m = manifest.get(slug, {})
        sdir = repo / "styles" / slug
        lic = Counter()
        comm_excl = []
        for p in sorted((sdir / "demo").rglob("*")) if (sdir / "demo").exists() else []:
            if not p.is_file():
                continue
            rel = f"styles/{slug}/demo/{p.relative_to(sdir / 'demo').as_posix()}"
            d = apply_reuse_overrides(classify_path(rel), rel, overrides)
            lic[d.spdx] += 1
            license_counter[d.spdx] += 1
            if not d.commercial:
                commercial_excluded[d.spdx] += 1
                if len(comm_excl) < 3:
                    comm_excl.append(rel)
        for extra in ("STYLE.md", "DEMO.md"):
            if (sdir / extra).exists():
                d = apply_reuse_overrides(classify_path(f"styles/{slug}/{extra}"),
                                          f"styles/{slug}/{extra}", overrides)
                lic[d.spdx] += 1
                license_counter[d.spdx] += 1
                if not d.commercial:
                    commercial_excluded[d.spdx] += 1
        # Browser report lives in the RECORDS (canonical); manifest entries for
        # checkpoint-skipped styles don't repeat it. Read from validated records.
        bv = m.get("browser_validation") or {}
        if not bv:
            vf = paths.validated / f"{slug}.jsonl"
            if vf.exists():
                for ln in vf.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    r0 = json.loads(ln)
                    if (r0.get("validation") or {}).get("browser"):
                        bv = r0["validation"]["browser"]
                        break
        rows.append({
            "slug": slug, "name": entry.get("name", ""),
            "status": m.get("status", "not_processed"),
            "film_tier": m.get("film_tier", ""),
            "frames": m.get("frames"), "frame_count_ok": m.get("frame_count_ok"),
            "records": m.get("records"),
            "browser": bv.get("status", "not_run"),
            "deterministic": bv.get("deterministic"),
            "voice_track_excluded": slug in VOICE_EXCLUDED_SLUGS,
            "license_mix": dict(lic),
            "commercial_excluded_examples": comm_excl,
            "errors": m.get("errors", []),
        })
    return {"rows": rows, "license_counter": dict(license_counter),
            "commercial_excluded_counter": dict(commercial_excluded),
            "repository_commit": manifest.get("repository_commit")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    a = ap.parse_args()
    paths = paths_for(".")
    repo = paths.raw_repo
    result = audit(paths, repo)
    rows = result["rows"]
    stats = {}
    sf = paths.hf_export / "statistics.json"
    if sf.exists():
        stats = json.loads(sf.read_text(encoding="utf-8"))
    md = ["# Dataset audit\n",
          f"Repository commit: `{result['repository_commit']}` · Catalog styles: {len(rows)}\n"]
    by_status = Counter(r["status"] for r in rows)
    md.append(f"Status counts: {dict(by_status)}\n")
    md.append(f"Film tiers: {dict(Counter(r['film_tier'] for r in rows))}\n")
    md.append(f"Browser validation: {dict(Counter(r['browser'] for r in rows))}\n")
    md.append(f"Deterministic (browser): {dict(Counter(str(r['deterministic']) for r in rows))}\n")
    md.append(f"Frame-count verification failures: {[r['slug'] for r in rows if r['frame_count_ok'] is False]}\n")
    md.append(f"Voice-track-excluded styles (no licence for narration): {sorted(VOICE_EXCLUDED_SLUGS)}\n")
    md.append("## License classification (demo trees + STYLE/DEMO.md)\n")
    md.append(f"- All files by SPDX: {result['license_counter']}")
    md.append(f"- Excluded from commercial profile by SPDX: {result['commercial_excluded_counter']}\n")
    md.append("| Style | Status | Tier | Frames | Records | Browser | Deterministic | Voice excl. | Errors |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        md.append(f"| {r['slug']} | {r['status']} | {r['film_tier']} | {r['frames']} | {r['records']} | "
                  f"{r['browser']} | {r['deterministic']} | {'yes' if r['voice_track_excluded'] else ''} | "
                  f"{'; '.join(r['errors'])[:80]} |")
    md.append("\n## HF export statistics\n```json\n" + json.dumps(stats, indent=2)[:4000] + "\n```")
    out = paths.reports / "dataset_audit.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    (paths.reports / "dataset_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    card = f"""# Lemo-Opuscar Multimodal SFT Dataset — Card

- Source: lemomo-ai/lemo-opuscar @ `{result['repository_commit']}` (99 styles)
- Records: {stats.get('total_records', '?')} total (see statistics.json); multimodal: {sum(v.get('multimodal_records',0) for v in stats.values() if isinstance(v, dict))}
- Frames: full original films at 1 FPS with timestamps (see manifests/<slug>.frames.json)
- Tasks: original_reconstruction, multimodal_visual_reconstruction, style_understanding,
  timeline_understanding, code_understanding, style_transfer_new_subject,
  synthetic_new_subject, synthetic_mutation
- Format: HF chat JSONL for Qwen4VLProcessor (real image parts); raw JSONL canonical.
- Validation: L0 static all records; L1 one-session browser determinism per style
  (upstream still.mjs primitives); L2 source-vs-render MSE sampled (see records).
  Known: released films diverge from current repo code at some timestamps for some
  styles (L2 evidence preserved per record).
- Licenses: code MIT, docs CC-BY-NC 4.0, films CC-BY 4.0 with exclusions
  (6 TTS voices, Clawd, third-party marks) — see reports/dataset_audit.md per-file audit.
- Splits: grouped by demo lineage 90/5/5 (no leakage of a demo's records across splits).
- Not included: any model training. Target-model compatibility: reports/model_compatibility.md
  (Unsloth status UNVERIFIED; safetensors is the training checkpoint, GGUF is inference-only).
"""
    (paths.reports / "dataset_card.md").write_text(card, encoding="utf-8")
    print(f"wrote {out} and reports/dataset_card.md")
    print(dict(by_status))


if __name__ == "__main__":
    main()
