"""Four-region notebook helpers (lazy matplotlib)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

FOUR_REGION_GROUP_ORDER: tuple[str, ...] = (
    "clean",
    "aleatoric_like",
    "epistemic_like",
    "ood_like",
)

_NON_SIGNAL_COLS = frozenset(
    {"group", "dataset_index", "clean_label", "noisy_label", "is_noisy"}
)

_GROUP_COLORS: dict[str, str] = {
    "clean": "#2ca02c",
    "aleatoric_like": "#d62728",
    "epistemic_like": "#1f77b4",
    "ood_like": "#ff7f0e",
}


def _slugify_plot_prefix(name: str) -> str:
    """Filesystem-safe run slug for plot filenames (e.g. ``cifar_resnet_stronger``)."""
    import re

    return re.sub(r"[^\w.-]+", "_", str(name).strip()).strip("_")


def _prefixed_plot_name(prefix: str | None, stem: str) -> str:
    """``{run_slug}_{stem}`` when *prefix* is set, else *stem*."""
    slug = _slugify_plot_prefix(prefix) if prefix else ""
    return f"{slug}_{stem}" if slug else stem


def _plot_file_prefix(
    *,
    filename_prefix: str | None,
    title_prefix: str,
) -> str | None:
    if filename_prefix is not None:
        return filename_prefix or None
    return title_prefix or None


def _ordered_groups(df) -> list[str]:
    order = [g for g in FOUR_REGION_GROUP_ORDER if g in df["group"].unique()]
    order += [g for g in df["group"].unique() if g not in order]
    return order


def is_unit_interval_signal(series) -> bool:
    """Heuristic: signal values lie in [0, 1] (suitable for 0.5 threshold diagnostics)."""
    import pandas as pd

    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return False
    return float(values.min()) >= -0.05 and float(values.max()) <= 1.05


def signal_threshold_fraction_table(
    df,
    metrics: Sequence[str],
    *,
    threshold: float = 0.5,
    unit_interval_only: bool = True,
):
    """
    Fraction of samples with signal > threshold, per ``group`` and per ``clean_label``.

    Skips non-[0, 1] metrics when ``unit_interval_only`` (e.g. variance).
    """
    import pandas as pd

    rows: list[dict[str, object]] = []
    for metric in metrics:
        if metric not in df.columns:
            continue
        if unit_interval_only and not is_unit_interval_signal(df[metric]):
            continue
        for slice_name, key in (("group", "group"), ("clean_label", "clean_label")):
            if key not in df.columns:
                continue
            for slice_value, grp in df.groupby(key, observed=True):
                values = grp[metric].dropna()
                count = int(values.shape[0])
                if count == 0:
                    continue
                rows.append(
                    {
                        "metric": metric,
                        "slice": slice_name,
                        "slice_value": slice_value,
                        "n": count,
                        "fraction_above_threshold": float((values > threshold).mean()),
                        "threshold": threshold,
                    }
                )
    return pd.DataFrame(rows)


def plot_four_region_metrics_by_clean_label(
    df,
    metrics: Sequence[str],
    out_dir: Path,
    *,
    title_prefix: str = "",
    filename_prefix: str | None = None,
) -> list[Path]:
    """
    Per-metric figure: one subplot per eval ``group``, boxplots over ``clean_label``.

    Diagnoses whether region-level means mask per-class effects inside each pool.
    """
    import matplotlib.pyplot as plt

    if "clean_label" not in df.columns:
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    groups = _ordered_groups(df)
    class_labels = sorted(int(v) for v in df["clean_label"].dropna().unique())

    file_prefix = _plot_file_prefix(
        filename_prefix=filename_prefix, title_prefix=title_prefix
    )

    for metric in metrics:
        if metric not in df.columns:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
        axes_flat = axes.flatten()
        for axis, group in zip(axes_flat, groups):
            grp = df.loc[df["group"] == group]
            box_data = [
                grp.loc[grp["clean_label"] == label, metric].dropna().values
                for label in class_labels
            ]
            axis.boxplot(
                box_data,
                tick_labels=[str(label) for label in class_labels],
            )
            axis.set_title(group, fontsize=9)
            axis.set_xlabel("clean_label")
            axis.tick_params(axis="x", labelrotation=45)
        for axis in axes_flat[len(groups) :]:
            axis.set_visible(False)

        prefix = f"{title_prefix} — " if title_prefix else ""
        fig.suptitle(f"{prefix}{metric} by class (faceted by group)", fontsize=10)
        fig.tight_layout()
        out_path = out_dir / _prefixed_plot_name(
            file_prefix, f"{metric}_by_clean_label.png"
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


def plot_signal_ecdf_by_group(
    df,
    metrics: Sequence[str],
    out_dir: Path,
    *,
    title_prefix: str = "",
    filename_prefix: str | None = None,
    threshold: float = 0.5,
    unit_interval_only: bool = True,
) -> list[Path]:
    """ECDF of each metric per eval group; vertical line at ``threshold``."""
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    groups = _ordered_groups(df)
    file_prefix = _plot_file_prefix(
        filename_prefix=filename_prefix, title_prefix=title_prefix
    )

    for metric in metrics:
        if metric not in df.columns:
            continue
        if unit_interval_only and not is_unit_interval_signal(df[metric]):
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for group in groups:
            values = np.sort(df.loc[df["group"] == group, metric].dropna().to_numpy())
            if values.size == 0:
                continue
            cumulative_fraction = np.arange(1, values.size + 1) / values.size
            color = _GROUP_COLORS.get(group, None)
            ax.step(values, cumulative_fraction, where="post", label=group, color=color)

        ax.axvline(threshold, color="gray", linestyle="--", linewidth=1, label=f"threshold={threshold}")
        prefix = f"{title_prefix} — " if title_prefix else ""
        ax.set_title(f"{prefix}{metric} ECDF by group", fontsize=10)
        ax.set_xlabel(metric)
        ax.set_ylabel("cumulative fraction")
        ax.set_xlim(0.0, 1.0)
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        out_path = out_dir / _prefixed_plot_name(
            file_prefix, f"{metric}_ecdf_by_group.png"
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


def run_four_region_class_diagnostics(
    df,
    metrics: Sequence[str],
    out_dir: Path,
    *,
    title_prefix: str = "",
    filename_prefix: str | None = None,
    threshold: float = 0.5,
) -> dict[str, object]:
    """
    Class-level diagnostics: per-label boxplots, ECDFs, and threshold fraction table.

    Returns ``{"plot_paths": [...], "threshold_table": DataFrame, "threshold_csv": Path}``.
    """
    out_dir = Path(out_dir)
    class_dir = out_dir / "by_clean_label"
    ecdf_dir = out_dir / "ecdf"
    plot_paths: list[Path] = []
    plot_paths.extend(
        plot_four_region_metrics_by_clean_label(
            df,
            metrics,
            class_dir,
            title_prefix=title_prefix,
            filename_prefix=filename_prefix,
        )
    )
    plot_paths.extend(
        plot_signal_ecdf_by_group(
            df,
            metrics,
            ecdf_dir,
            title_prefix=title_prefix,
            filename_prefix=filename_prefix,
            threshold=threshold,
        )
    )
    threshold_table = signal_threshold_fraction_table(
        df, metrics, threshold=threshold, unit_interval_only=True
    )
    threshold_csv = out_dir / "signal_fraction_above_threshold.csv"
    if not threshold_table.empty:
        threshold_table.to_csv(threshold_csv, index=False)
    else:
        threshold_csv = None

    return {
        "plot_paths": plot_paths,
        "threshold_table": threshold_table,
        "threshold_csv": threshold_csv,
    }


def four_region_signals_dataframe(results_dir: Path):
    """Load ``per_sample_signals.csv`` from a four-region run directory."""
    import pandas as pd

    csv_path = Path(results_dir) / "per_sample_signals.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"No per_sample_signals.csv under {results_dir}")
    df = pd.read_csv(csv_path)
    if "group" not in df.columns:
        raise ValueError(f"{csv_path} has no 'group' column")
    return ensure_coherence_columns(df)


def ensure_coherence_columns(df):
    """Add ``coherence_*`` from legacy ``inverse_coherence_*`` when missing."""
    import pandas as pd

    out = df.copy()
    for backend in ("dualxda", "ek_fak", "graddot"):
        coh_col = f"coherence_{backend}"
        inv_col = f"inverse_coherence_{backend}"
        if coh_col not in out.columns and inv_col in out.columns:
            out[coh_col] = 1.0 - pd.to_numeric(out[inv_col], errors="coerce")
    return out


def list_four_region_signal_columns(df) -> list[str]:
    """Numeric signal columns suitable for per-group plots."""
    import pandas as pd

    return [
        c
        for c in df.columns
        if c not in _NON_SIGNAL_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]


def plot_four_region_metrics_by_group(
    df,
    metrics: Sequence[str],
    out_dir: Path,
    *,
    title_prefix: str = "",
    filename_prefix: str | None = None,
    kind: str = "box",
) -> list[Path]:
    """One figure per metric: distribution of values across the four eval pools."""
    import matplotlib.pyplot as plt
    import pandas as pd

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    order = [g for g in FOUR_REGION_GROUP_ORDER if g in df["group"].unique()]
    order += [g for g in df["group"].unique() if g not in order]
    plot_df = df.copy()
    plot_df["group"] = pd.Categorical(plot_df["group"], categories=order, ordered=True)
    file_prefix = _plot_file_prefix(
        filename_prefix=filename_prefix, title_prefix=title_prefix
    )

    for metric in metrics:
        if metric not in plot_df.columns:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        grouped = [plot_df.loc[plot_df["group"] == g, metric].dropna() for g in order]
        if kind == "violin":
            parts = ax.violinplot(grouped, showmeans=True, showmedians=False)
            ax.set_xticks(range(1, len(order) + 1))
            ax.set_xticklabels(order, rotation=20, ha="right")
            for body in parts["bodies"]:
                body.set_alpha(0.7)
        else:
            plot_df.boxplot(column=metric, by="group", ax=ax, grid=False)
            fig.suptitle("")
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelrotation=20)

        prefix = f"{title_prefix} — " if title_prefix else ""
        ax.set_title(f"{prefix}{metric}", fontsize=10)
        ax.set_ylabel(metric)
        fig.tight_layout()
        out_path = out_dir / _prefixed_plot_name(file_prefix, f"{metric}_by_group.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


def plot_all_four_region_metrics(
    results_dir: Path,
    out_dir: Path | None = None,
    *,
    metrics: Iterable[str] | None = None,
    title_prefix: str = "",
) -> list[Path]:
    """Convenience: load CSV from ``results_dir`` and plot every (or selected) metric."""
    df = four_region_signals_dataframe(results_dir)
    cols = list(metrics) if metrics is not None else list_four_region_signal_columns(df)
    target = out_dir or (Path(results_dir) / "analysis" / "four_region_metrics")
    return plot_four_region_metrics_by_group(
        df,
        cols,
        target,
        title_prefix=title_prefix or Path(results_dir).name,
        filename_prefix=Path(results_dir).name,
    )


__all__ = [
    "FOUR_REGION_GROUP_ORDER",
    "ensure_coherence_columns",
    "four_region_signals_dataframe",
    "list_four_region_signal_columns",
    "plot_all_four_region_metrics",
    "plot_four_region_metrics_by_group",
]
