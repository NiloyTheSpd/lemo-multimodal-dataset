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

from lemo_dataset.compat import inspect_target_model, write_report
a = cli("Inspect model/mmproj compatibility").parse_args()
paths = paths_for(".")
info = inspect_target_model()
p = write_report(info, paths.reports)
print("wrote", p)
print("unsloth:", info["unsloth_support"]["status"])
