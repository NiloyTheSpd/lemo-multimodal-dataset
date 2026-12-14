import argparse, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lemo_dataset.config import load_all_configs, paths_for

def cli(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config-dir", default="config")
    p.add_argument("--styles", nargs="*", default=None, help="subset of style slugs")
    p.add_argument("--force", action="store_true")
    p.add_argument("--film-tier", choices=["release_1080p","pages_720p"], default=None)
    p.add_argument("--browser-validate", action="store_true")
    p.add_argument("--repo-source", default=None, help="existing clone to symlink into data/raw")
    return p

from lemo_dataset.extract import discover_styles
from lemo_dataset.pipeline import ensure_repo
a = cli("Inspect repository, licenses, catalog").parse_args()
paths = paths_for("."); cfg = load_all_configs(a.config_dir)
if a.repo_source: cfg["_repo_source"] = a.repo_source
info = ensure_repo(paths, source=a.repo_source)
print("repo:", info)
styles = discover_styles(paths.raw_repo)
print(f"catalog styles: {len(styles)}")
for s in styles[:5]: print(s["slug"], s["duration_catalog_sec"])
print("total catalog duration (s):", round(sum(s['duration_catalog_sec'] or 0 for s in styles), 1))
missing = [s["slug"] for s in styles if not s["dir_present"]]
print("dirs missing on disk:", missing or "none")
print("licenses: code=MIT docs=CC-BY-NC-4.0 films=CC-BY-4.0 (per-file detail in REUSE.toml; see provenance.py)")
