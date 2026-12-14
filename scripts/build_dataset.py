import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lemo_dataset.config import load_all_configs, paths_for
from lemo_dataset.export import export_hf
from lemo_dataset.pipeline import build_dataset, load_all_validated
from lemo_dataset.split import grouped_split


def main():
    p = argparse.ArgumentParser(description="Build final dataset + splits + HF export")
    p.add_argument("--config-dir", default="config")
    p.add_argument("--styles", nargs="*", default=None)
    p.add_argument("--all", action="store_true", help="all catalog styles")
    p.add_argument("--pilot", action="store_true", help="5 representative styles")
    p.add_argument("--force", action="store_true")
    p.add_argument("--film-tier", choices=["release_1080p", "pages_720p"], default=None)
    p.add_argument("--browser-validate", action="store_true")
    p.add_argument("--repo-source", default=None,
                   help="existing clone to symlink into data/raw")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    paths = paths_for(".")
    cfg = load_all_configs(a.config_dir)
    if a.repo_source:
        cfg["_repo_source"] = a.repo_source
    styles = a.styles
    if a.pilot:
        styles = ["woodcut", "microgame", "silent-film", "watercolor", "brick-toy"]
    build_dataset(paths, cfg, styles=styles, force=a.force,
                  browser_validate=a.browser_validate, film_tier=a.film_tier)
    recs = load_all_validated(paths)
    if styles:
        recs = [r for r in recs if r["style"]["slug"] in styles]
    splits = grouped_split(recs, seed=cfg["generation"].get("seed", 42),
                           heldout_styles=set(cfg["training_format"].get("heldout_styles", [])))
    for name, rs in splits.items():
        for r in rs:
            r["split"] = name
    # Relative "data/..." image paths (portable dataset; resolve from project root).
    stats = export_hf(recs, paths.hf_export, "data")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
