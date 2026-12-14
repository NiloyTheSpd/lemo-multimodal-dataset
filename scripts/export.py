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

from lemo_dataset.pipeline import load_all_validated
from lemo_dataset.split import grouped_split
from lemo_dataset.export import export_hf
import json
a = cli("Export Hugging Face dataset").parse_args()
paths = paths_for("."); cfg = load_all_configs(a.config_dir)
recs = load_all_validated(paths)
splits = grouped_split(recs, seed=cfg["generation"].get("seed",42))
for name, rs in splits.items():
    for r in rs: r["split"] = name
stats = export_hf(recs, paths.hf_export, "data")  # relative, portable paths
print(json.dumps(stats, indent=2, ensure_ascii=False))
