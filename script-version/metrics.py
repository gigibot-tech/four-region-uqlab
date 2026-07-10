#!/usr/bin/env python3
"""Step 3: Score uncertainty signals (AUROC) and write per_sample_signals.csv."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from uqlab_core.data import build_run_data
from uqlab_core.data.datasets.registry import load_classification_dataset
from uqlab_core.data.splits.four_region import DEFAULT_FOUR_REGION_PRESET
from uqlab_core.evaluation import score_uncertainty_signals
from uqlab_core.shared.config.classification import ExperimentConfig
from uqlab_core.shared.utils.classification import auto_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Score signals and export per-sample CSV.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory (e.g. results/main/fashion_mlp)",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    run_dir = (args.run_dir if args.run_dir.is_absolute() else SCRIPT_ROOT / args.run_dir).resolve()
    cache_path = run_dir / "cache" / "eval_outputs.pt"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing {cache_path} (run attribution.py first)")

    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    seed = args.seed if args.seed is not None else int(meta.get("seed", 42))

    config_path = run_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing {config_path}")
    cfg = ExperimentConfig.from_yaml(config_path)
    cfg.data.partition_mode = "four_region"
    cfg.data.class_regions = deepcopy(DEFAULT_FOUR_REGION_PRESET)

    set_seed(seed)
    device = auto_device("auto")
    load_classification_dataset(cfg.data.dataset_name, root=REPO_ROOT / cfg.paths.data_root)
    bundle = build_run_data(cfg, REPO_ROOT, seed=seed, device=device)

    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    eval_outputs = {"signal_table": payload["signal_table"]}

    print(f"Scoring signals → {run_dir}")
    summary = score_uncertainty_signals(
        eval_outputs, bundle, results_dir=run_dir, device=device, seed=seed,
    )
    csv_path = run_dir / "per_sample_signals.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Expected {csv_path}")
    print(f"Wrote {csv_path}")
    if summary.get("auroc_rows"):
        print("Top AUROC (aleatoric / epistemic):")
        for row in summary["auroc_rows"][:5]:
            name, alea, epis = row[0], row[1], row[2]
            print(f"  {name:40s}  {alea:.3f}  {epis:.3f}")
    rel = run_dir.relative_to(SCRIPT_ROOT) if run_dir.is_relative_to(SCRIPT_ROOT) else run_dir
    print(f"Next: python evaluate.py --run-dir {rel}")


if __name__ == "__main__":
    main()
