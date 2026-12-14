"""Per-style pipeline orchestration with checkpoint/resume.

Stages per style: inventory -> film -> probe/frames -> audio -> derivatives
-> analyze -> records(original+synthetic) -> validate. Each completed stage
is checkpointed to data/checkpoints/<slug>.json; reruns skip finished stages
unless force=True. Failures are recorded per style, never silent.
"""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from pathlib import Path

from . import analyze as analyze_mod
from . import media
from .builders import _format_target, build_original_records, display_files
from .config import ProjectPaths
from .extract import collect_code_files, discover_styles, load_style
from .provenance import sha256_file
from .synthesize import make_synthetic_plans, mutate_project
from .validate import browser_determinism, static_contract_check

log = logging.getLogger("lemo_dataset")


def ensure_repo(paths: ProjectPaths, source: str | None = None) -> dict:
    paths.ensure()
    repo = paths.raw_repo
    info = {"path": str(repo), "mode": None, "commit": None}
    if (repo / "styles").exists():
        info["mode"] = "existing"
    elif source and Path(source).exists():
        src = Path(source).resolve()
        if repo.is_symlink():
            repo.unlink()
        elif repo.exists() and repo.is_dir() and not any(repo.iterdir()):
            repo.rmdir()
        if not repo.exists() and not repo.is_symlink():
            repo.symlink_to(src, target_is_directory=True)
        info["mode"] = f"symlink->{source}"
    else:
        subprocess.run(["git", "clone", "--progress",
                        "https://github.com/lemomo-ai/lemo-opuscar.git", str(repo)],
                       check=True)
        info["mode"] = "cloned"
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    info["commit"] = r.stdout.strip() or None
    return info


class Checkpoint:
    def __init__(self, paths: ProjectPaths, slug: str):
        self.file = paths.checkpoints / f"{slug}.json"
        self.data = json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else {"slug": slug, "steps": {}}

    def done(self, step: str) -> bool:
        return self.data["steps"].get(step, {}).get("status") == "done"

    def mark(self, step: str, status: str = "done", detail: dict | None = None):
        self.data["steps"][step] = {"status": status, "detail": detail or {}}
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")


def process_style(slug: str, paths: ProjectPaths, cfg: dict, repo_info: dict,
                  catalog_entry: dict, force: bool = False,
                  browser_validate: bool = False, film_tier: str | None = None) -> dict:
    ck = Checkpoint(paths, slug)
    repo = paths.raw_repo
    entry: dict = {"slug": slug, "status": "ok", "errors": []}
    try:
        def step(name):
            return force or not ck.done(name)

        # inventory
        if step("inventory"):
            style = load_style(repo, slug)
            collected = collect_code_files(style["dir"], repo=repo)
            ck.mark("inventory", detail={"text_files": len(collected["text_files"]),
                                         "binaries": len(collected["binaries"]),
                                         "has_style_md": style["has_style_md"],
                                         "has_demo_md": style["has_demo_md"]})
        else:
            style = load_style(repo, slug)
            collected = collect_code_files(style["dir"], repo=repo)

        # film (original demo video)
        film_info = {}
        film_path = paths.original_videos / f"{slug}.mp4"
        if step("film"):
            expected = (catalog_entry.get("film_720p") or {}).get("sha256")
            film_info = media.download_film(
                slug, paths.original_videos, cfg["sources"],
                expected_720p_sha256=expected,
                prefer=film_tier or cfg["sources"].get("prefer_tier", "release_1080p"))
            ck.mark("film", detail={k: film_info[k] for k in ("tier", "sha256", "url")})
        else:
            film_info = {"path": str(film_path), "tier": ck.data["steps"]["film"]["detail"].get("tier", ""),
                         "sha256": sha256_file(film_path) if film_path.exists() else ""}

        # probe + frames @1FPS
        frames = []
        frame_meta_file = paths.manifests / f"{slug}.frames.json"
        if step("frames"):
            probe = media.probe_video(film_path)
            frames = media.extract_frames_1fps(
                film_path, paths.extracted_frames, slug,
                fps=cfg["frames"].get("fps", 1), quality=cfg["frames"].get("jpeg_quality", 2))
            ok = media.frame_count_ok(probe["duration_sec"], len(frames),
                                      cfg["frames"].get("expected_count_tolerance_sec", 1.5))
            entry["frame_count_ok"] = ok
            if not ok:
                entry["errors"].append(
                    f"frame count {len(frames)} vs duration {probe['duration_sec']:.1f}s outside tolerance")
            frame_meta_file.write_text(json.dumps(
                {"probe": probe, "frames": [{k: v for k, v in f.items() if k != "abs_path"} for f in frames]},
                indent=2), encoding="utf-8")
            ck.mark("frames", detail={"count": len(frames), "probe": probe})
        else:
            probe = ck.data["steps"]["frames"]["detail"]["probe"]
            saved = json.loads(frame_meta_file.read_text(encoding="utf-8"))["frames"]
            frames = saved

        # audio (+ embedded subtitles when present)
        if step("audio"):
            if probe.get("has_audio"):
                dest = paths.original_audio / f"{slug}.wav"
                media.extract_audio(film_path, dest)
                entry["audio"] = str(dest)
            sub = media.extract_subtitles(film_path, paths.original_audio / f"{slug}.srt")
            entry["embedded_subtitles"] = str(sub) if sub else None
            ck.mark("audio", detail={"has_audio": probe.get("has_audio", False)})

        # derivatives (training images; originals untouched). abs paths for analysis:
        for f in frames:
            f["abs_path"] = str(paths.extracted_frames / f["image_path"])
        if step("derivatives"):
            max_edge = cfg["frames"].get("derivative_max_edge", 1024)
            for f in frames:
                name = Path(f["image_path"]).name
                dest = paths.training_images / slug / name
                if not dest.exists():
                    media.make_derivative(f["abs_path"], dest, max_edge=max_edge,
                                          quality=cfg["frames"].get("derivative_quality", 88))
            ck.mark("derivatives", detail={"max_edge": max_edge})
        for f in frames:
            f["train_image_path"] = f"training_images/{slug}/{Path(f['image_path']).name}"
            if "train_width" not in f:
                # derivative dims (for image-token accounting) — read once
                from PIL import Image
                dp = paths.training_images / slug / Path(f["image_path"]).name
                if dp.exists():
                    with Image.open(dp) as im:
                        f["train_width"], f["train_height"] = im.size

        # analyze
        stats, changes = {}, []
        if step("analyze"):
            for f in frames:
                stats[f["frame_id"]] = analyze_mod.frame_stats(f["abs_path"])
            changes = analyze_mod.timeline_changes(frames)
            (paths.manifests / f"{slug}.analysis.json").write_text(
                json.dumps({"stats": stats, "changes": changes}, indent=2), encoding="utf-8")
            ck.mark("analyze", detail={"frames_analyzed": len(stats)})
        elif (paths.manifests / f"{slug}.analysis.json").exists():
            saved = json.loads((paths.manifests / f"{slug}.analysis.json").read_text(encoding="utf-8"))
            stats, changes = saved["stats"], saved["changes"]

        # records
        records = []
        if step("records"):
            style_full = dict(style)
            style_full.update({"name": catalog_entry.get("name", slug),
                               "film_title": catalog_entry.get("film_title", ""),
                               "duration_catalog_sec": catalog_entry.get("duration_catalog_sec")})
            seed = cfg["generation"].get("seed", 42) + (abs(hash(slug)) % 10000)
            subjects = cfg["generation"].get("new_subjects", [])
            new_subject = subjects[seed % len(subjects)] if subjects else None
            change_points = sorted(changes, key=lambda c: -c["mean_abs_change"])[:6]
            if probe.get("has_audio"):
                audio_rel = f"original_audio/{slug}.wav"
            else:
                audio_rel = ""
            finfo = dict(film_info)
            records = build_original_records(
                style_full, collected["text_files"], frames, commit=repo_info.get("commit", ""),
                film_info=finfo, frame_stats=stats, change_points=change_points,
                new_subject=new_subject, seed=seed,
                n_visual_records=cfg["generation"].get("per_style_targets", {}).get("multimodal_visual_reconstruction", 2))
            for r in records:
                r["media"]["original_audio"] = audio_rel
                r["spec"]["fps"] = 24
            # synthetic expansion (controlled mutations; clearly labeled)
            files_disp = display_files(collected["text_files"], slug)
            plans = make_synthetic_plans(style_full, files_disp, cfg["generation"], seed=cfg["generation"].get("seed", 42))
            for i, plan in enumerate(plans, start=1):
                mut_files, desc = mutate_project(
                    files_disp, new_title=plan.get("new_title"), palette_from=plan.get("palette_from"),
                    palette_to=plan.get("palette_to"), duration=plan.get("duration"), seed=plan["seed"],
                    new_subject=plan.get("new_subject"))
                rec = {
                    "id": f"{slug}__{plan['kind']}__{i:02d}", "task_type": plan["kind"],
                    "style": {"slug": slug, "name": style_full["name"]},
                    "spec": {"width": frames[0]["width"] if frames else 1920,
                             "height": frames[0]["height"] if frames else 1080, "fps": 24,
                             "duration_sec": records[0]["spec"]["duration_sec"] if records else None,
                             "render_contract": "stateless_render_t"},
                    "prompt": {"user_request": (
                        f"Make a film in the '{style_full['name']}' style"
                        + (f" on the new subject '{plan.get('new_subject')}'." if plan.get("new_subject") else
                           " with a controlled variation (palette/title).")
                        + " Preserve every style invariant; return treatment + complete render(t) code."),
                        "treatment": {"plan": plan, "mutation": desc}},
                    "visual_inputs": ([{"timestamp_sec": frames[0]["timestamp_sec"],
                                        "image_path": frames[0].get("train_image_path", ""),
                                        "width": frames[0]["width"], "height": frames[0]["height"],
                                        "frame_id": frames[0].get("frame_id", "")}]
                                       if (plan["kind"] == "synthetic_new_subject" and frames) else []),
                    "code_files": mut_files,
                    "media": {"original_video": finfo.get("path", ""), "original_audio": audio_rel},
                    "provenance": {"repository": "lemomo-ai/lemo-opuscar", "commit": repo_info.get("commit", ""),
                                   "source_style": slug, "origin": plan["kind"],
                                   "derived_from": f"{slug}_demo", "mutation": desc},
                    "validation": {}, "lineage": slug,
                }
                rec["assistant"] = _format_target(
                    f"# {plan.get('new_title') or style_full['name']}\nSynthetic {plan['kind']} variant of the "
                    f"{style_full['name']} style. Mutations applied: {desc['mutations'] or 'none (no-op guard)'}", mut_files)
                records.append(rec)
            ck.mark("records", detail={"count": len(records)})
        else:
            vf = paths.validated / f"{slug}.jsonl"
            if vf.exists():
                records = [json.loads(ln) for ln in vf.read_text(encoding="utf-8").splitlines() if ln.strip()]

        # validate
        if step("validate"):
            for r in records:
                st = static_contract_check(r.get("code_files", [])) if r.get("code_files") else {"tier": "L0_static", "skipped": "no code target"}
                r["validation"] = {"static": st}
            if browser_validate:
                rep = browser_determinism(repo, slug,
                                          original_frames_dir=paths.extracted_frames / slug)
                entry["browser_validation"] = rep
                for r in records:
                    if r["task_type"] in ("original_reconstruction", "multimodal_visual_reconstruction"):
                        r["validation"]["browser"] = rep
            ck.mark("validate", detail={"records": len(records)})
        # write validated records (always, cheap)
        vf = paths.validated / f"{slug}.jsonl"
        vf.parent.mkdir(parents=True, exist_ok=True)
        with open(vf, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        entry.update({"records": len(records), "frames": len(frames),
                      "film_tier": film_info.get("tier", ""), "probe_duration": probe.get("duration_sec"),
                      "text_files": len(collected["text_files"]), "binaries": len(collected["binaries"])})
        return entry
    except Exception as e:  # noqa: BLE001 - per-style isolation, recorded loudly
        log.exception("style %s failed", slug)
        entry["status"] = "failed"
        entry["errors"].append(str(e)[:800])
        return entry


def build_dataset(paths: ProjectPaths, cfg: dict, styles: list[str] | None = None,
                  force: bool = False, browser_validate: bool = False,
                  film_tier: str | None = None) -> dict:
    repo_info = ensure_repo(paths, source=cfg.get("_repo_source"))
    catalog = discover_styles(paths.raw_repo)
    by_slug = {c["slug"]: c for c in catalog}
    wanted = styles or [c["slug"] for c in catalog]
    manifest = {"repository_commit": repo_info.get("commit"), "repo_mode": repo_info.get("mode"),
                "styles": {}}
    for slug in wanted:
        if slug not in by_slug:
            manifest["styles"][slug] = {"slug": slug, "status": "failed",
                                        "errors": ["not in catalog.json"]}
            continue
        log.info("processing %s", slug)
        manifest["styles"][slug] = process_style(
            slug, paths, cfg, repo_info, by_slug[slug], force=force,
            browser_validate=browser_validate, film_tier=film_tier)
    mp = paths.manifests / "dataset_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_all_validated(paths: ProjectPaths) -> list[dict]:
    out = []
    for f in sorted(paths.validated.glob("*.jsonl")):
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                out.append(json.loads(ln))
    return out
