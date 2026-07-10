"""
Four-region benchmark — **one public entry** for notebooks.

Everything (config, split, train, collect, score, plots) lives behind :func:`run`.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uqlab_core.data import build_run_data, describe_four_region_split
from uqlab_core.data.datasets.registry import get_dataset_spec
from uqlab_core.data.splits.four_region import DEFAULT_FOUR_REGION_PRESET
from uqlab_core.evaluation.reporting.attribution_distribution_summary import (
    DIST_SIGNAL_COLS,
    all_distribution_signal_cols,
)
from uqlab_core.runner.notebook_run import (
    NotebookContext,
    apply_attribution_backends,
    setup_notebook,
)
from uqlab_core.runner.train_eval import run_paper_experiment
from uqlab_core.shared.config.classification import ExperimentConfig

DATASETS: dict[str, dict[str, str]] = {
    "fashion_mnist": {
        "config": "configs/experiment/four_region_fashion_mlp.yaml",
        "run_name": "fashion_mlp",
    },
    "cifar10": {
        "config": "configs/experiment/four_region_cifar_resnet.yaml",
        "run_name": "cifar_resnet",
    },
}


@dataclass
class Result:
    """Everything produced by :func:`run` (only if you need to inspect artifacts)."""

    dataset: str
    run_name: str
    run_dir: Path
    cfg: ExperimentConfig
    bundle: Any
    model: Any
    eval_summary: dict[str, Any]
    analysis: Any = None


def _enable_distribution_signals(cfg: ExperimentConfig) -> None:
    backends = list(getattr(cfg.evaluation, "attribution_backends", None) or ("dualxda",))
    mids = all_distribution_signal_cols(backends)
    cfg.evaluation.signals.setdefault("attribution", [])
    for mid in mids:
        if mid not in cfg.evaluation.signals["attribution"]:
            cfg.evaluation.signals["attribution"].append(mid)


def run(
    dataset: str = "cifar10",
    *,
    seed: int = 42,
    device_str: str = "auto",
    results_subdir: str = "results/four_region_benchmark",
    enable_graddot: bool = True,
    enable_ek_fac: bool | None = None,
    class_regions: dict[str, Any] | None = None,
    log: bool = True,
) -> Result:
    """
    Full four-region benchmark in **one call** — no substeps for the notebook.

    1. Environment (path, device, seed)
    2. Config + four-region class partition
    3. Data split + tensor packs
    4. Train classifier
    5. Attribution / uncertainty signals + AUROC
    6. Box plots + distribution + pairwise tables
    """
    ctx = setup_notebook(
        seed=seed,
        device_str=device_str,
        results_subdir=results_subdir,
        reload_modules=False,
    )

    key = (dataset or "cifar10").lower()
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from: {list(DATASETS)}")

    preset = DATASETS[key]
    run_name = preset["run_name"]
    config_path = ctx.root / preset["config"]
    run_dir = ctx.results_base / run_name

    cfg = ExperimentConfig.from_yaml(config_path)
    cfg.data.partition_mode = "four_region"
    cfg.data.class_regions = deepcopy(class_regions or DEFAULT_FOUR_REGION_PRESET)

    use_ek_fac = ctx.has_kronfluence if enable_ek_fac is None else enable_ek_fac
    apply_attribution_backends(cfg, enable_graddot=enable_graddot, enable_ek_fac=use_ek_fac)
    _enable_distribution_signals(cfg)

    if log:
        spec = get_dataset_spec(cfg.data.dataset_name)
        print(
            f"Dataset: {cfg.data.dataset_name} ({spec.num_classes} classes) | "
            f"Model: {cfg.model.architecture} | Device: {ctx.device}"
        )
        print(f"Results: {run_dir}")

    bundle = build_run_data(cfg, ctx.root, seed=ctx.seed, device=ctx.device)
    if log:
        print("Split sizes:")
        for label, count in describe_four_region_split(
            bundle.split_spec, cfg.data.class_regions
        ).items():
            print(f"  {label}: {count}")

    out = run_paper_experiment(
        cfg,
        bundle,
        run_dir,
        device=ctx.device,
        seed=ctx.seed,
        config_path=config_path,
        persist=True,
        log=log,
    )

    if log and out.get("eval_summary", {}).get("auroc_rows"):
        print("\nAUROC one-vs-rest (top signals):")
        print(f"  {'signal':38s}  {'aleatoric':>10s}  {'epistemic':>10s}  {'ood':>8s}")
        for row in out["eval_summary"]["auroc_rows"][:8]:
            name, alea, epis, ood = row[0], row[1], row[2], row[3] if len(row) > 3 else None
            ood_s = f"{ood:.3f}" if ood is not None else "—"
            print(f"  {name:38s}  {alea:10.3f}  {epis:10.3f}  {ood_s:>8s}")

    from uqlab_core.evaluation.reporting.four_region_analysis import analyze_four_region_run

    analysis = analyze_four_region_run(
        run_dir,
        title_prefix=run_name,
        device=ctx.device,
        enable_graddot=enable_graddot,
        enable_ek_fac=use_ek_fac,
        log=log,
    )

    return Result(
        dataset=key,
        run_name=run_name,
        run_dir=run_dir,
        cfg=cfg,
        bundle=bundle,
        model=out["model"],
        eval_summary=out["eval_summary"],
        analysis=analysis,
    )


__all__ = ["DATASETS", "Result", "run"]
