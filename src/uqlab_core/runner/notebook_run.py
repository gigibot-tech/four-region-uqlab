"""
Notebook helpers — bootstrap, setup, and one-call experiment runners.

Four-region benchmark: ``setup_notebook`` → ``run_four_region_benchmark``.
Paper flow: ``setup_notebook`` → ``run_notebook_experiment``.
"""

from __future__ import annotations

import importlib.util
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from uqlab_core.data import build_run_data, describe_four_region_split
from uqlab_core.data.datasets.registry import get_dataset_spec
from uqlab_core.data.splits.four_region import DEFAULT_FOUR_REGION_PRESET
from uqlab_core.evaluation.reporting.attribution_distribution_summary import (
    DIST_SIGNAL_COLS,
    all_distribution_signal_cols,
)
from uqlab_core.runner.train_eval import run_paper_experiment
from uqlab_core.shared.config.classification import ExperimentConfig
from uqlab_core.shared.utils.classification import auto_device, set_seed

FOUR_REGION_NOTEBOOK_DATASETS: dict[str, dict[str, str]] = {
    "fashion_mnist": {
        "config": "configs/experiment/four_region_fashion_mlp.yaml",
        "run_name": "fashion_mlp",
    },
    "cifar10": {
        "config": "configs/experiment/four_region_cifar_resnet.yaml",
        "run_name": "cifar_resnet",
    },
}


def apply_attribution_backends(
    cfg: Any,
    *,
    enable_graddot: bool = False,
    enable_ek_fac: bool = False,
) -> None:
    """
    Pick which attribution **backend** runs at eval time.

    A backend is the method that scores how much each training sample influenced
    each test prediction (DualXDA, GradDot, or EK-FAC). Metric ids come from
    :mod:`uqlab_core.evaluation.signals.catalog`.
    """
    from uqlab_core.evaluation.signals.catalog import (
        AttributionBackend,
        attribution_distribution_metric_ids,
        attribution_metric_ids,
    )

    backends: list[str] = [AttributionBackend.DUALXDA.value]
    attribution = list(attribution_metric_ids(AttributionBackend.DUALXDA))
    attribution.extend(attribution_distribution_metric_ids(AttributionBackend.DUALXDA))
    if enable_graddot:
        backends.append(AttributionBackend.GRADDOT.value)
        attribution.extend(attribution_metric_ids(AttributionBackend.GRADDOT))
        attribution.extend(attribution_distribution_metric_ids(AttributionBackend.GRADDOT))
    if enable_ek_fac:
        try:
            import kronfluence  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "enable_ek_fac=True but kronfluence is not installed. Run: pip install kronfluence"
            ) from exc
        backends.append(AttributionBackend.EK_FAK.value)
        attribution.extend(attribution_metric_ids(AttributionBackend.EK_FAK))
        attribution.extend(attribution_distribution_metric_ids(AttributionBackend.EK_FAK))
    cfg.evaluation.attribution_backends = backends
    cfg.evaluation.signals["attribution"] = attribution


def is_notebook_glossary_metric(metric_id: str) -> bool:
    """Headline metrics shown in four-region notebook Step 5 glossary."""
    if metric_id.startswith("coherence_") or metric_id.startswith("inverse_"):
        return True
    return metric_id in (
        "expected_entropy",
        "mutual_info",
        "inverse_logit_magnitude",
        "attribution_entropy_dualxda",
        "attribution_participation_dualxda",
    )


def notebook_preview_signal_columns(df) -> list[str]:
    """Preferred per-sample preview columns for notebook Step 5 tables."""
    preferred = [
        "attribution_participation_dualxda",
        "attribution_entropy_dualxda",
        "coherence_dualxda",
        "inverse_coherence_dualxda",
        "mutual_info",
        "expected_entropy",
    ]
    cols = [c for c in preferred if c in df.columns]
    if cols:
        return cols
    return [
        c
        for c in df.columns
        if c.startswith("coherence_")
        or c.startswith("inverse_")
        or c in ("expected_entropy", "mutual_info")
    ][:6]


def default_four_region_plot_metrics(
    *,
    enable_graddot: bool = False,
    enable_ek_fac: bool = False,
    report_profile: str = "synthesis",
) -> list[str]:
    """Primary metrics for four-region box plots."""
    from uqlab_core.evaluation.reporting.four_region_synthesis_profile import (
        is_synthesis_profile,
        synthesis_plot_metrics,
    )
    from uqlab_core.evaluation.signals.catalog import (
        AttributionBackend,
        predictive_baseline_ids,
    )

    if is_synthesis_profile(report_profile):
        return synthesis_plot_metrics(
            enable_graddot=enable_graddot,
            enable_ek_fac=enable_ek_fac,
        )

    backend = AttributionBackend.DUALXDA.value
    metrics = [
        f"attribution_entropy_{backend}",
        f"attribution_participation_{backend}",
        f"coherence_{backend}",
        f"inverse_coherence_{backend}",
    ]
    if enable_ek_fac:
        metrics.append(f"coherence_{AttributionBackend.EK_FAK.value}")
        metrics.append(f"inverse_coherence_{AttributionBackend.EK_FAK.value}")
    if enable_graddot:
        metrics.append(f"coherence_{AttributionBackend.GRADDOT.value}")
        metrics.append(f"inverse_coherence_{AttributionBackend.GRADDOT.value}")
    metrics.extend(predictive_baseline_ids())
    return metrics


def default_four_region_runs(root: Any) -> list[dict[str, Any]]:
    """Preset run entries for the four-region benchmark notebook."""
    root = Path(root)
    return [
        {
            "name": "fashion_mlp",
            "config_path": root / "configs/experiment/four_region_fashion_mlp.yaml",
            "config_relpath": "configs/experiment/four_region_fashion_mlp.yaml",
            "dataset": "fashion_mnist",
            "class_regions": deepcopy(DEFAULT_FOUR_REGION_PRESET),
        },
        {
            "name": "cifar_resnet",
            "config_path": root / "configs/experiment/four_region_cifar_resnet.yaml",
            "config_relpath": "configs/experiment/four_region_cifar_resnet.yaml",
            "dataset": "cifar10",
            "class_regions": deepcopy(DEFAULT_FOUR_REGION_PRESET),
        },
        {
            "name": "cifar_dinov2",
            "config_path": root / "configs/experiment/four_region_cifar_dinov2.yaml",
            "config_relpath": "configs/experiment/four_region_cifar_dinov2.yaml",
            "dataset": "cifar10",
            "class_regions": deepcopy(DEFAULT_FOUR_REGION_PRESET),
        },
    ]


DEFAULT_FOUR_REGION_RUN_NAMES: tuple[str, ...] = (
    "fashion_mlp",
    "cifar_resnet",
    "cifar_dinov2",
)


def select_four_region_runs(
    root: Any,
    names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Return preset run entries whose ``name`` is in ``names`` (order preserved)."""
    catalog = {entry["name"]: entry for entry in default_four_region_runs(root)}
    chosen = tuple(names) if names is not None else DEFAULT_FOUR_REGION_RUN_NAMES
    missing = [n for n in chosen if n not in catalog]
    if missing:
        known = ", ".join(sorted(catalog))
        raise ValueError(f"Unknown run name(s) {missing}; choose from: {known}")
    return [catalog[n] for n in chosen]


FOUR_REGION_LEARNING_MODES: tuple[str, ...] = ("default", "stronger")


def apply_four_region_learning_mode(cfg: ExperimentConfig, mode: str = "default") -> dict[str, Any]:
    """
    Override training hyperparameters for paper-flow runs.

    ``default`` — use YAML values unchanged.
    ``stronger`` — longer training (24 epochs) and lower LR (5e-4) for harder fits
    (e.g. CIFAR ResNet under the four-region partition).
    """
    key = str(mode).strip().lower()
    if key == "default":
        return {}
    if key != "stronger":
        raise ValueError(f"Unknown learning_mode {mode!r}; use one of {FOUR_REGION_LEARNING_MODES}")

    cfg.training.epochs = max(int(cfg.training.epochs), 24)
    cfg.training.learning_rate = min(float(cfg.training.learning_rate), 5e-4)
    return {
        "epochs": cfg.training.epochs,
        "learning_rate": cfg.training.learning_rate,
    }


def four_region_run_subdir(base_name: str, learning_mode: str = "default") -> str:
    """Results folder name under ``results/notebook_four_region_paper/``."""
    key = str(learning_mode).strip().lower()
    if key == "default":
        return base_name
    if key not in FOUR_REGION_LEARNING_MODES:
        raise ValueError(f"Unknown learning_mode {learning_mode!r}; use one of {FOUR_REGION_LEARNING_MODES}")
    return f"{base_name}_{key}"


@dataclass
class NotebookContext:
    """Environment returned by :func:`setup_notebook`."""

    root: Path
    device: Any
    seed: int
    has_kronfluence: bool
    results_base: Path


@dataclass
class FourRegionRunResult:
    """Output of :func:`run_four_region` / :func:`run_four_region_experiment`."""

    dataset: str
    run_name: str
    run_dir: Path
    cfg: ExperimentConfig
    bundle: Any
    model: Any
    eval_summary: dict[str, Any]
    enable_graddot: bool
    enable_ek_fac: bool
    analysis: Any = None


def _bootstrap_uqlab_path() -> Path:
    for base in (Path.cwd(), *Path.cwd().parents):
        for path in (
            base / "notebooks" / "bootstrap_uqlab.py",
            base / "uqlab-streamlit" / "notebooks" / "bootstrap_uqlab.py",
            base / "four-region-benchmark" / "notebooks" / "bootstrap_uqlab.py",
        ):
            if not path.is_file():
                continue
            spec = importlib.util.spec_from_file_location("_uqlab_bootstrap", path)
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            return mod.ensure_uqlab_path()
    raise ModuleNotFoundError(
        "bootstrap_uqlab.py not found — open uqlab-streamlit/notebooks/ in Jupyter"
    )


def setup_notebook(
    *,
    seed: int = 42,
    device_str: str = "auto",
    results_subdir: str = "results/four_region_benchmark",
    reload_modules: bool = True,
) -> NotebookContext:
    """
    Bootstrap ``src/`` on ``sys.path``, set seed/device, return notebook context.

    Call once at the top of a notebook before any other ``uqlab_core`` imports.
    """
    root = _bootstrap_uqlab_path()
    if reload_modules:
        for mod in list(sys.modules):
            if mod in ("uqlab", "uqlab_core") or mod.startswith(("uqlab.", "uqlab_core.")):
                del sys.modules[mod]

    set_seed(seed)
    device = auto_device(device_str)
    has_kronfluence = importlib.util.find_spec("kronfluence") is not None
    results_base = root / results_subdir
    results_base.mkdir(parents=True, exist_ok=True)
    return NotebookContext(
        root=root,
        device=device,
        seed=seed,
        has_kronfluence=has_kronfluence,
        results_base=results_base,
    )


def run_notebook_experiment(
    config: ExperimentConfig,
    results_dir: Path,
    *,
    project_root: Path,
    seed: int = 42,
    device: Any | None = None,
    device_str: str = "auto",
    config_path: Path | None = None,
    persist: bool = True,
    log: bool = False,
) -> dict[str, Any]:
    """
    One call: ``build_run_data`` → ``run_paper_experiment``.

    Skips Streamlit banners; writes the same artifacts when ``persist=True``.
    """
    set_seed(seed)
    dev = device or auto_device(device_str)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    from uqlab_core.runner.config import extract_run_config

    run_cfg = extract_run_config(config)
    bundle = build_run_data(
        config,
        project_root,
        seed=seed,
        device=dev,
        feature_cache_dir=project_root / config.paths.feature_cache_dir,
        feature_batch_size=run_cfg.feature_batch_size,
    )

    return run_paper_experiment(
        config,
        bundle,
        results_dir,
        device=dev,
        seed=seed,
        config_path=config_path,
        persist=persist,
        log=log,
    )


def _enable_distribution_signals(cfg: ExperimentConfig) -> None:
    backends = list(getattr(cfg.evaluation, "attribution_backends", None) or ("dualxda",))
    mids = all_distribution_signal_cols(backends)
    cfg.evaluation.signals.setdefault("attribution", [])
    for mid in mids:
        if mid not in cfg.evaluation.signals["attribution"]:
            cfg.evaluation.signals["attribution"].append(mid)


def run_four_region_experiment(
    dataset: str,
    ctx: NotebookContext,
    *,
    class_regions: dict[str, Any] | None = None,
    enable_graddot: bool = True,
    enable_ek_fac: bool | None = None,
    analyze: bool = True,
    log: bool = True,
) -> FourRegionRunResult:
    """
    Four-region benchmark: config → split/data → train → collect → score [→ plots].

    Prefer :func:`run_four_region` in notebooks (includes :func:`setup_notebook`).
    """
    key = (dataset or "cifar10").lower()
    if key not in FOUR_REGION_NOTEBOOK_DATASETS:
        raise ValueError(
            f"Unknown dataset {dataset!r}. Choose from: {list(FOUR_REGION_NOTEBOOK_DATASETS)}"
        )
    preset = FOUR_REGION_NOTEBOOK_DATASETS[key]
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

    analysis = None
    if analyze:
        from uqlab_core.evaluation.reporting.four_region_analysis import analyze_four_region_run

        analysis = analyze_four_region_run(
            run_dir,
            title_prefix=run_name,
            device=ctx.device,
            enable_graddot=enable_graddot,
            enable_ek_fac=use_ek_fac,
            report_profile="synthesis",
            log=log,
        )

    return FourRegionRunResult(
        dataset=key,
        run_name=run_name,
        run_dir=run_dir,
        cfg=cfg,
        bundle=bundle,
        model=out["model"],
        eval_summary=out["eval_summary"],
        enable_graddot=enable_graddot,
        enable_ek_fac=use_ek_fac,
        analysis=analysis,
    )


def run_four_region(
    dataset: str,
    *,
    seed: int = 42,
    device_str: str = "auto",
    results_subdir: str = "results/four_region_benchmark",
    enable_graddot: bool = True,
    enable_ek_fac: bool | None = None,
    log: bool = True,
) -> FourRegionRunResult:
    """Deprecated alias — use :func:`uqlab_core.four_region.run`."""
    from uqlab_core.four_region import run as _run

    r = _run(
        dataset,
        seed=seed,
        device_str=device_str,
        results_subdir=results_subdir,
        enable_graddot=enable_graddot,
        enable_ek_fac=enable_ek_fac,
        log=log,
    )
    return FourRegionRunResult(
        dataset=r.dataset,
        run_name=r.run_name,
        run_dir=r.run_dir,
        cfg=r.cfg,
        bundle=r.bundle,
        model=r.model,
        eval_summary=r.eval_summary,
        enable_graddot=enable_graddot,
        enable_ek_fac=enable_ek_fac if enable_ek_fac is not None else False,
        analysis=r.analysis,
    )


def run_four_region_benchmark(
    runs: list[dict[str, Any]],
    ctx: NotebookContext,
    *,
    enable_graddot: bool = False,
    enable_ek_fac: bool | None = None,
    log: bool = True,
) -> list[Path]:
    """
    Run each four-region benchmark entry (YAML + class_regions preset).

    Internally: load config → ``apply_attribution_backends`` → ``run_notebook_experiment``.
    """
    use_ek_fac = ctx.has_kronfluence if enable_ek_fac is None else enable_ek_fac
    completed: list[Path] = []
    for entry in runs:
        cfg = ExperimentConfig.from_yaml(entry["config_path"])
        cfg.data.partition_mode = "four_region"
        cfg.data.class_regions = deepcopy(entry["class_regions"])
        apply_attribution_backends(cfg, enable_graddot=enable_graddot, enable_ek_fac=use_ek_fac)

        run_dir = ctx.results_base / entry["name"]
        if log:
            print(f"=== {entry['name']} ===")
        run_notebook_experiment(
            cfg,
            run_dir,
            project_root=ctx.root,
            seed=ctx.seed,
            device=ctx.device,
            config_path=Path(entry["config_path"]),
            persist=True,
            log=log,
        )
        completed.append(run_dir)
    if log:
        print("Done:", completed)
    return completed


__all__ = [
    "DEFAULT_FOUR_REGION_RUN_NAMES",
    "FOUR_REGION_LEARNING_MODES",
    "FOUR_REGION_NOTEBOOK_DATASETS",
    "FourRegionRunResult",
    "NotebookContext",
    "apply_attribution_backends",
    "apply_four_region_learning_mode",
    "default_four_region_plot_metrics",
    "default_four_region_runs",
    "four_region_run_subdir",
    "select_four_region_runs",
    "run_four_region",
    "run_four_region_benchmark",
    "run_four_region_experiment",
    "run_notebook_experiment",
    "setup_notebook",
]
