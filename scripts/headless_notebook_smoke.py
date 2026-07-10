#!/usr/bin/env python3
"""Headless smoke test — flattened notebook flow (Fashion-MNIST, DualXDA only)."""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STREAMLIT_SRC = ROOT.parent / "uqlab-streamlit" / "src"
sys.path.insert(0, str(STREAMLIT_SRC))

import torch

from uqlab_core.data import build_run_data, describe_four_region_split
from uqlab_core.data.datasets.registry import load_classification_dataset
from uqlab_core.data.splits.four_region import DEFAULT_FOUR_REGION_PRESET
from uqlab_core.evaluation import collect_uncertainty_signals, score_uncertainty_signals
from uqlab_core.evaluation.reporting.four_region_reporting import (
    four_region_signals_dataframe,
    plot_four_region_metrics_by_group,
)
from uqlab_core.models.training import train_classifier
from uqlab_core.runner.notebook_run import apply_attribution_backends, default_four_region_plot_metrics
from uqlab_core.shared.config.classification import ExperimentConfig
from uqlab_core.shared.utils.classification import auto_device, set_seed


def main() -> None:
    project_root = STREAMLIT_SRC.parent
    set_seed(42)
    device = auto_device("auto")

    cfg = ExperimentConfig.from_yaml(
        project_root / "configs/experiment/four_region_fashion_mlp.yaml"
    )
    load_classification_dataset(cfg.data.dataset_name, root=project_root / cfg.paths.data_root)

    cfg.data.partition_mode = "four_region"
    cfg.data.class_regions = deepcopy(DEFAULT_FOUR_REGION_PRESET)

    bundle = build_run_data(cfg, project_root, seed=42, device=device)
    assert describe_four_region_split(bundle.split_spec)["train (all regions with training data)"] > 0

    model, _ = train_classifier(cfg, bundle, device)

    run_dir = project_root / "results/four_region_benchmark/_headless_smoke"
    run_dir.mkdir(parents=True, exist_ok=True)
    apply_attribution_backends(cfg, enable_graddot=False, enable_ek_fac=False)

    eval_outputs = collect_uncertainty_signals(
        model, cfg, bundle, results_dir=run_dir, device=device,
    )

    dualxda_path = run_dir / "zwischen" / "02_influence_dualxda.pt"
    assert dualxda_path.is_file(), "missing DualXDA influence matrix"
    dual = torch.load(dualxda_path, map_location="cpu", weights_only=False)
    assert len(dual["shape"]) == 2

    eval_summary = score_uncertainty_signals(
        eval_outputs, bundle, results_dir=run_dir, device=device, seed=42,
    )
    assert (run_dir / "per_sample_signals.csv").is_file()
    assert eval_summary.get("auroc_rows")

    df = four_region_signals_dataframe(run_dir)
    assert "inverse_coherence_dualxda" in df.columns
    metrics = default_four_region_plot_metrics(enable_graddot=False, enable_ek_fac=False)
    metrics = [m for m in metrics if m in df.columns]
    paths = plot_four_region_metrics_by_group(
        df, metrics, run_dir / "analysis/plots", title_prefix="smoke"
    )
    assert paths
    print("headless smoke OK:", run_dir)


if __name__ == "__main__":
    main()
