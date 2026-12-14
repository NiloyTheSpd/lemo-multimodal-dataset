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

from lemo_dataset.pipeline import build_dataset, load_all_validated
a = cli("Build multimodal records (real image parts)").parse_args()
logging.basicConfig(level=logging.INFO)
paths = paths_for("."); cfg = load_all_configs(a.config_dir)
if a.repo_source: cfg["_repo_source"] = a.repo_source
build_dataset(paths, cfg, styles=a.styles)
recs = load_all_validated(paths)
mm = [r for r in recs if r.get("visual_inputs")]
print(f"multimodal records: {len(mm)} / {len(recs)}")
