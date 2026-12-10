#!/usr/bin/env python3
"""Generate hydraulic leak scenarios.   Usage: python scripts/03_generate_scenarios.py --config configs/pilot.yaml [--limit 5] [--resume]"""
import argparse, logging, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ltown_aug.generate import run_generation
from ltown_aug.dataset_io import resolve_cfg_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/pilot.yaml"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N scenarios (smoke test)")
    ap.add_argument("--resume", action="store_true", help="skip scenarios already accepted in <output_dir>/status")
    ap.add_argument("--output-dir", default=None, help="override paths.output_dir")
    a = ap.parse_args()
    cfg = resolve_cfg_paths(yaml.safe_load(open(a.config)), ROOT)
    if a.output_dir:
        cfg["paths"]["output_dir"] = a.output_dir
    Path(cfg["paths"]["log_dir"]).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(Path(cfg["paths"]["log_dir"]) / f"{cfg['run']['run_name']}_generate.log"),
            logging.StreamHandler(),
        ],
    )
    print(run_generation(cfg, resume=a.resume, limit=a.limit))


if __name__ == "__main__":
    main()
