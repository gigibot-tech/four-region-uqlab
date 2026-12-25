#!/usr/bin/env python3
"""Step 1: Train a classifier on the four-region partition."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from copy import deepcopy
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from uqlab_core.data import build_run_data, describe_four_region_split
from uqlab_core.data.datasets.registry import load_classification_dataset
from uqlab_core.data.splits.four_region import DEFAULT_FOUR_REGION_PRESET
from uqlab_core.models.training import train_classifier
from uqlab_core.runner.config import extract_run_config
from uqlab_core.runner.notebook_run import (
    apply_four_region_learning_mode,
    four_region_run_subdir,
)
from uqlab_core.run_artifacts import save_run_checkpoint
from uqlab_core.shared.config.classification import ExperimentConfig
from uqlab_core.shared.utils.classification import auto_device, set_seed

PRESETS: dict[str, tuple[str, str]] = {
    "fashion_mnist": ("configs/experiment/four_region_fashion_mlp.yaml", "fashion_mlp"),
    "cifar10": ("configs/experiment/four_region_cifar_resnet.yaml", "cifar_resnet"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train on the four-region partition.")
    parser.add_argument("--dataset", choices=sorted(PRESETS), default="fashion_mnist")
    parser.add_argument("--run-name", default=None, help="Output folder name under results/main/")
    parser.add_argument("--config", type=Path, default=None, help="YAML config override")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path, default=None, help="Output directory")
    parser.add_argument(
        "--learning-mode",
        choices=("default", "stronger"),
        default="default",
        help='stronger: 24 epochs @ 5e-4 (matches notebook LEARNING_MODE="stronger")',
    )
    args = parser.parse_args()

    rel_config, default_name = PRESETS[args.dataset]
    run_name = args.run_name or four_region_run_subdir(default_name, args.learning_mode)
    config_path = (args.config or REPO_ROOT / rel_config).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    run_dir = (args.run_dir or SCRIPT_ROOT / "results" / "main" / run_name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = auto_device("auto")

    cfg = ExperimentConfig.from_yaml(config_path)
    cfg.data.partition_mode = "four_region"
    cfg.data.class_regions = deepcopy(DEFAULT_FOUR_REGION_PRESET)
    overrides = apply_four_region_learning_mode(cfg, args.learning_mode)
    load_classification_dataset(cfg.data.dataset_name, root=REPO_ROOT / cfg.paths.data_root)

    bundle = build_run_data(cfg, REPO_ROOT, seed=args.seed, device=device)
    if overrides:
        print(f"Learning overrides: {overrides}")
    print(
        f"Training: epochs={cfg.training.epochs}, lr={cfg.training.learning_rate}, "
        f"batch={cfg.training.train_batch_size}"
    )
    print(f"Run: {run_name} | device={device} | output={run_dir}")
    print("Split sizes:")
    for label, count in describe_four_region_split(bundle.split_spec, cfg.data.class_regions).items():
        print(f"  {label}: {count}")

    model, prior_epoch_loaded = train_classifier(cfg, bundle, device)
    run_cfg = extract_run_config(cfg)

    shutil.copy2(config_path, run_dir / "config.yaml")
    meta = {
        "run_name": run_name,
        "dataset": args.dataset,
        "config_path": str(config_path),
        "seed": args.seed,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    ckpt_path = save_run_checkpoint(
        run_dir,
        model=model,
        prior_epoch_loaded=prior_epoch_loaded,
        epochs=run_cfg.epochs,
        hidden_dim=run_cfg.hidden_dim,
        dropout=run_cfg.dropout,
        num_classes=run_cfg.dataset_spec.num_classes,
        dinov2_model=run_cfg.dinov2_model,
    )
    if ckpt_path is None:
        raise RuntimeError("Failed to write checkpoint.pt")
    print(f"Wrote {ckpt_path}")
    print(f"Next: python attribution.py --run-dir {run_dir.relative_to(SCRIPT_ROOT)}")


if __name__ == "__main__":
    main()
