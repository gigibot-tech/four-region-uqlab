"""
Spearman / Pearson correlations between uncertainty signals and graded targets.

Four-region Step~6 diagnostic on a **single** completed run: per-sample rank
correlation within eval slices (e.g. ``noisy_region``).

This is **not** the vendor ``disentanglement_error`` metric from
``cifar10_paper_flow.ipynb`` paper mode, which retrains across a sweep grid and
correlates **global** ``expected_entropy`` / ``mutual_info`` means against
**accuracy** across sweep points (see ``campaign_score.py``).

Here:
- Restrict to eval slices (noisy-region classes 0--3, clean-region 6--7, packs).
- Targets: supporter covariates from the influence row (``label_disagreement``,
  ``noisy_support_ratio``, ``conflicting_supporters``) plus partition flags.
- Optional stratification by ``clean_label``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import stats

from uqlab_core.evaluation.reporting.four_region_reporting import (
    FOUR_REGION_GROUP_ORDER,
    list_four_region_signal_columns,
)
from uqlab_core.evaluation.reporting.zwischen_audit import load_influence_matrix_from_zwischen
from uqlab_core.evaluation.signals.attribution import normalized_entropy_from_labels

DEFAULT_NOISY_REGION_CLASSES: tuple[int, ...] = (0, 1, 2, 3)
DEFAULT_CLEAN_REGION_CLASSES: tuple[int, ...] = (6, 7)

DEFAULT_TARGETS: tuple[str, ...] = (
    "is_noisy",
    "label_flipped",
    "class_train_noise_rate",
    "noisy_support_ratio",
    "label_disagreement",
    "conflicting_supporters",
)

# Task~2 graded severity (synthesis doc Appendix B) — prefer these over full DEFAULT_TARGETS.
TASK2_TARGETS: tuple[str, ...] = ("label_disagreement", "noisy_support_ratio")

SLICE_FNS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "all": lambda df: df,
    "noisy_region": lambda df: df[df["clean_label"].isin(DEFAULT_NOISY_REGION_CLASSES)],
    "clean_region": lambda df: df[df["clean_label"].isin(DEFAULT_CLEAN_REGION_CLASSES)],
    "aleatoric_pack": lambda df: df[df["group"] == "aleatoric_like"],
    "epistemic_pack": lambda df: df[df["group"] == "epistemic_like"],
    "clean_pack": lambda df: df[df["group"] == "clean"],
}

__all__ = [
    "DEFAULT_CLEAN_REGION_CLASSES",
    "DEFAULT_NOISY_REGION_CLASSES",
    "DEFAULT_TARGETS",
    "TASK2_TARGETS",
    "SLICE_FNS",
    "SpearmanRow",
    "compute_supporter_covariates_from_influence",
    "enrich_eval_covariates",
    "four_region_signal_spearman_report",
    "print_four_region_signal_spearman",
    "rank_correlation",
    "spearman_table",
]


@dataclass(frozen=True)
class SpearmanRow:
    slice: str
    stratify_clean_label: int | None
    signal: str
    target: str
    method: str
    rho: float
    p_value: float
    n: int
    target_std: float
    skip_reason: str | None = None


def rank_correlation(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    method: str = "spearman",
    min_n: int = 5,
) -> tuple[float, float, int, str | None]:
    """Return (rho, p_value, n, skip_reason)."""
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[mask]
    ys = ys[mask]
    n = int(xs.size)
    if n < min_n:
        return float("nan"), float("nan"), n, f"n<{min_n}"
    if float(np.std(xs)) < 1e-12:
        return float("nan"), float("nan"), n, "constant signal"
    if float(np.std(ys)) < 1e-12:
        return float("nan"), float("nan"), n, "constant target"
    if method == "spearman":
        result = stats.spearmanr(xs, ys)
    elif method == "pearson":
        result = stats.pearsonr(xs, ys)
    else:
        raise ValueError(f"method must be 'spearman' or 'pearson', got {method!r}")
    rho = float(result.statistic)
    p = float(result.pvalue)
    if rho != rho:
        return float("nan"), float("nan"), n, "undefined correlation"
    return rho, p, n, None


def _load_num_classes(run_dir: Path) -> int:
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            cfg = summary.get("config") or {}
            data = cfg.get("data") if isinstance(cfg, dict) else {}
            if isinstance(data, dict) and data.get("num_classes"):
                return int(data["num_classes"])
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return 10


def enrich_eval_covariates(df: pd.DataFrame, run_dir: Path) -> pd.DataFrame:
    """Add label-flip and class-level training noise-rate columns."""
    out = df.copy()
    if "clean_label" in out.columns and "noisy_label" in out.columns:
        out["label_flipped"] = (
            out["clean_label"].astype(int) != out["noisy_label"].astype(int)
        ).astype(float)
    train_path = Path(run_dir) / "training_data.csv"
    if train_path.is_file():
        train_df = pd.read_csv(train_path)
        if {"clean_label", "is_noisy"}.issubset(train_df.columns):
            rates = train_df.groupby("clean_label")["is_noisy"].mean()
            out["class_train_noise_rate"] = out["clean_label"].map(rates).astype(float)
    return out


def compute_supporter_covariates_from_influence(
    run_dir: Path,
    df: pd.DataFrame,
    *,
    backend: str = "dualxda",
    top_k: int = 10,
    predictions: torch.Tensor | None = None,
) -> pd.DataFrame:
    """
    Top-$k$ supporter stats from ``zwischen/02_influence_{backend}.pt``.

    Training rows align with ``training_data.csv`` row order (same as collect).
    """
    run_dir = Path(run_dir)
    out = df.copy()
    matrix = load_influence_matrix_from_zwischen(run_dir, backend)
    if matrix is None:
        return out

    train_path = run_dir / "training_data.csv"
    if not train_path.is_file():
        return out
    train_df = pd.read_csv(train_path)
    n_train = int(matrix.shape[1])
    if len(train_df) != n_train:
        raise ValueError(
            f"Influence train dim {n_train} != training_data rows {len(train_df)}"
        )

    train_clean = train_df["clean_label"].to_numpy(dtype=np.int64)
    train_noisy = train_df["is_noisy"].astype(bool).to_numpy()
    n_eval = min(int(matrix.shape[0]), len(out))
    num_classes = _load_num_classes(run_dir)

    if predictions is None:
        results_path = run_dir / "results.pt"
        if results_path.is_file():
            payload = torch.load(results_path, map_location="cpu", weights_only=False)
            predictions = payload.get("predictions")
    if predictions is None:
        predictions = out["clean_label"].to_numpy(dtype=np.int64)
    else:
        predictions = predictions.long().flatten().numpy()

    noisy_ratio = np.full(n_eval, np.nan, dtype=np.float64)
    disagreement = np.full(n_eval, np.nan, dtype=np.float64)
    conflicting = np.full(n_eval, np.nan, dtype=np.float64)

    for i in range(n_eval):
        row = matrix[i].abs()
        k = min(top_k, int(row.numel()))
        if k == 0:
            noisy_ratio[i] = 0.0
            disagreement[i] = 0.0
            conflicting[i] = 0.0
            continue
        top_idx = torch.topk(row, k).indices.numpy()
        pred = int(predictions[i])
        noisy_ratio[i] = float(train_noisy[top_idx].mean())
        disagreement[i] = normalized_entropy_from_labels(
            torch.tensor(train_clean[top_idx], dtype=torch.long),
            num_classes,
        )
        conflicting[i] = float((train_clean[top_idx] != pred).sum())

    out.loc[out.index[:n_eval], "noisy_support_ratio"] = noisy_ratio
    out.loc[out.index[:n_eval], "label_disagreement"] = disagreement
    out.loc[out.index[:n_eval], "conflicting_supporters"] = conflicting
    return out


def spearman_table(
    df: pd.DataFrame,
    signal_cols: Iterable[str],
    *,
    targets: Iterable[str] = DEFAULT_TARGETS,
    slices: Iterable[str] | None = None,
    stratify_by_clean_label: bool = False,
    method: str = "spearman",
    min_n: int = 5,
) -> pd.DataFrame:
    """Full correlation grid: slice × (optional class) × signal × target."""
    slice_names = list(slices or SLICE_FNS.keys())
    target_set = set(targets)
    signal_list = [s for s in signal_cols if s not in target_set]
    rows: list[dict[str, Any]] = []

    def _run_block(sub: pd.DataFrame, slice_name: str, label: int | None) -> None:
        for target in targets:
            if target not in sub.columns:
                continue
            y = sub[target].astype(float).to_numpy()
            target_std = float(np.nanstd(y)) if y.size else float("nan")
            for signal in signal_list:
                if signal not in sub.columns:
                    continue
                rho, p, n, skip = rank_correlation(
                    sub[signal].astype(float).to_numpy(),
                    y,
                    method=method,
                    min_n=min_n,
                )
                rows.append(
                    {
                        "slice": slice_name,
                        "stratify_clean_label": label,
                        "signal": signal,
                        "target": target,
                        "method": method,
                        "rho": rho,
                        "p_value": p,
                        "n": n,
                        "target_std": target_std,
                        "skip_reason": skip,
                    }
                )

    for slice_name in slice_names:
        fn = SLICE_FNS.get(slice_name)
        if fn is None:
            continue
        base = fn(df)
        if base.empty:
            continue
        if stratify_by_clean_label and "clean_label" in base.columns:
            for label in sorted(base["clean_label"].dropna().unique()):
                sub = base[base["clean_label"] == label]
                _run_block(sub, slice_name, int(label))
        else:
            _run_block(base, slice_name, None)

    return pd.DataFrame(rows)


def print_four_region_signal_spearman(
    table: pd.DataFrame,
    *,
    slices: Sequence[str] | None = None,
    targets: Sequence[str] | None = None,
    top_k: int = 5,
) -> None:
    """Human-readable Spearman summary (vendor-style)."""
    if table.empty:
        print("\nSignal Spearman: (no rows)")
        return

    want_slices = list(slices or table["slice"].unique())
    want_targets = list(targets or table["target"].unique())
    print("\nSignal rank correlations (Spearman ρ, signal vs target):")

    for slice_name in want_slices:
        sub = table[(table["slice"] == slice_name) & (table["stratify_clean_label"].isna())]
        if sub.empty:
            continue
        for target in want_targets:
            tsub = sub[sub["target"] == target]
            if tsub.empty:
                continue
            valid = tsub[tsub["skip_reason"].isna()].copy()
            if valid.empty:
                skipped = tsub["skip_reason"].iloc[0]
                n = int(tsub["n"].iloc[0]) if len(tsub) else 0
                print(f"\n  [{slice_name}] target={target} (n={n}) — skipped: {skipped}")
                continue
            valid = valid.reindex(valid["rho"].abs().sort_values(ascending=False).index)
            n = int(valid["n"].iloc[0])
            print(f"\n  [{slice_name}] target={target} (n={n})")
            for _, row in valid.head(top_k).iterrows():
                print(
                    f"    {row['signal']:38s}  ρ={row['rho']:+.3f}  "
                    f"p={row['p_value']:.4f}"
                )

    strat = table[table["stratify_clean_label"].notna()]
    if not strat.empty:
        print("\n  Stratified by clean_label (top |ρ| per class, first target only):")
        target0 = want_targets[0] if want_targets else strat["target"].iloc[0]
        for label in sorted(strat["stratify_clean_label"].unique()):
            sub = strat[
                (strat["stratify_clean_label"] == label) & (strat["target"] == target0)
            ]
            sub = sub[sub["skip_reason"].isna()]
            if sub.empty:
                continue
            best = sub.reindex(sub["rho"].abs().sort_values(ascending=False).index).iloc[0]
            print(
                f"    class {int(label):d}: {best['signal']} vs {target0} "
                f"ρ={best['rho']:+.3f} (n={int(best['n'])})"
            )


def four_region_signal_spearman_report(
    run_dir: Path,
    df: pd.DataFrame | None = None,
    *,
    signal_cols: Sequence[str] | None = None,
    targets: Sequence[str] = DEFAULT_TARGETS,
    slices: Sequence[str] | None = None,
    influence_backend: str = "dualxda",
    top_k: int = 10,
    stratify_by_clean_label: bool = True,
    out_dir: Path | None = None,
    log: bool = True,
    log_profile: str | None = None,
) -> dict[str, Any]:
    """
    Enrich eval table, compute Spearman grid, save CSV, optional log.

    Writes ``signal_spearman.csv`` and ``signal_spearman_by_class.csv``.
    """
    run_dir = Path(run_dir)
    if df is None:
        from uqlab_core.evaluation.reporting.four_region_reporting import (
            four_region_signals_dataframe,
        )

        df = four_region_signals_dataframe(run_dir)

    enriched = enrich_eval_covariates(df, run_dir)
    enriched = compute_supporter_covariates_from_influence(
        run_dir,
        enriched,
        backend=influence_backend,
        top_k=top_k,
    )

    if signal_cols is None:
        signal_cols = list_four_region_signal_columns(enriched)
    else:
        signal_cols = [c for c in signal_cols if c in enriched.columns]

    present_targets = [t for t in targets if t in enriched.columns]
    slice_names = list(slices or SLICE_FNS.keys())

    table = spearman_table(
        enriched,
        signal_cols,
        targets=present_targets,
        slices=slice_names,
        stratify_by_clean_label=False,
        min_n=5,
    )
    by_class = spearman_table(
        enriched,
        signal_cols,
        targets=present_targets,
        slices=slice_names,
        stratify_by_clean_label=stratify_by_clean_label,
        min_n=5,
    )

    if out_dir is None:
        out_dir = run_dir / "analysis" / "four_region_metrics"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "signal_spearman.csv"
    table.to_csv(csv_path, index=False)
    by_class_path = out_dir / "signal_spearman_by_class.csv"
    by_class.to_csv(by_class_path, index=False)

    if log:
        from uqlab_core.evaluation.reporting.four_region_synthesis_profile import (
            SYNTHESIS_TASK2_SLICE,
            SYNTHESIS_TASK2_SIGNALS,
            SYNTHESIS_TASK2_TARGETS,
            is_synthesis_profile,
            print_synthesis_task2,
        )

        if is_synthesis_profile(log_profile):
            print_synthesis_task2(table)
        else:
            print_four_region_signal_spearman(
                table,
                slices=slice_names,
                targets=present_targets,
            )
        print(f"\nSaved signal Spearman tables: {csv_path}")

    return {
        "df_enriched": enriched,
        "table": table,
        "by_class": by_class,
        "csv_path": csv_path,
        "by_class_csv_path": by_class_path,
    }
