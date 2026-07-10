#!/usr/bin/env python3
"""Step 2: Compute DualXDA attribution and per-sample signal table."""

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
from uqlab_core.evaluation import collect_uncertainty_signals
from uqlab_core.evaluation.reporting.attribution_distribution_summary import all_distribution_signal_cols
from uqlab_core.models.training import build_model_for_run
from uqlab_core.runner.config import extract_run_config
from uqlab_core.runner.notebook_run import apply_attribution_backends
from uqlab_core.shared.config.classification import ExperimentConfig
from uqlab_core.shared.utils.classification import auto_device, set_seed


def _load_run_dir(run_dir_arg: Path) -> Path:
    run_dir = run_dir_arg.resolve()
    if not (run_dir / "checkpoint.pt").is_file():
        raise FileNotFoundError(f"Missing checkpoint.pt in {run_dir} (run train.py first)")
    return run_dir


def _load_meta(run_dir: Path) -> dict:
    meta_path = run_dir / "run_meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text())
    return {"seed": 42}


def _load_model(cfg: ExperimentConfig, bundle, run_dir: Path, device: torch.device):
    run_cfg = extract_run_config(cfg)
    data_pack = bundle.data_pack
    model, _ = build_model_for_run(
        config=cfg,
        num_classes=run_cfg.dataset_spec.num_classes,
        feature_dim=data_pack.get("feature_dim"),
        mode=data_pack["mode"],
        device=device,
        feature_batch_size=run_cfg.feature_batch_size,
        epochs=0,
    )
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict")
    if not state:
        raise RuntimeError("checkpoint.pt has no model_state_dict")
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def _configure_signals(cfg: ExperimentConfig) -> None:
    apply_attribution_backends(cfg, enable_graddot=False, enable_ek_fac=False)
    mids = all_distribution_signal_cols(["dualxda"])
    cfg.evaluation.signals.setdefault("attribution", [])
    for mid in mids:
        if mid not in cfg.evaluation.signals["attribution"]:
            cfg.evaluation.signals["attribution"].append(mid)


def main() -> None:
    parser = argparse.ArgumentParser(description="DualXDA attribution for a trained run.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory (e.g. results/main/fashion_mlp)",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    run_dir = _load_run_dir(args.run_dir if args.run_dir.is_absolute() else SCRIPT_ROOT / args.run_dir)
    meta = _load_meta(run_dir)
    seed = args.seed if args.seed is not None else int(meta.get("seed", 42))

    config_path = run_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing {config_path}")
    cfg = ExperimentConfig.from_yaml(config_path)
    cfg.data.partition_mode = "four_region"
    cfg.data.class_regions = deepcopy(DEFAULT_FOUR_REGION_PRESET)
    _configure_signals(cfg)

    set_seed(seed)
    device = auto_device("auto")
    load_classification_dataset(cfg.data.dataset_name, root=REPO_ROOT / cfg.paths.data_root)
    bundle = build_run_data(cfg, REPO_ROOT, seed=seed, device=device)
    model = _load_model(cfg, bundle, run_dir, device)

    print(f"Collecting signals → {run_dir}")
    eval_outputs = collect_uncertainty_signals(
        model, cfg, bundle, results_dir=run_dir, device=device,
    )
    dualxda_path = run_dir / "zwischen" / "02_influence_dualxda.pt"
    if not dualxda_path.is_file():
        raise FileNotFoundError(f"Expected DualXDA matrix at {dualxda_path}")

    cache_dir = run_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    signal_table = {
        name: tensor.detach().cpu()
        for name, tensor in eval_outputs["signal_table"].items()
    }
    torch.save(
        {"signal_table": signal_table, "seed": seed},
        cache_dir / "eval_outputs.pt",
    )
    print(f"Wrote {dualxda_path}")
    print(f"Cached signal table: {cache_dir / 'eval_outputs.pt'}")
    rel = run_dir.relative_to(SCRIPT_ROOT) if run_dir.is_relative_to(SCRIPT_ROOT) else run_dir
    print(f"Next: python metrics.py --run-dir {rel}")


if __name__ == "__main__":
    main()
