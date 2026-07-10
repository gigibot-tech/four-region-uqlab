"""Attribution distribution tables for four-region notebooks (no plotting)."""

from __future__ import annotations

from pathlib import Path

from typing import Sequence

import pandas as pd
import torch

from uqlab_core.evaluation.scoring import auroc_skip_reason, binary_auroc_vs_group
from uqlab_core.evaluation.reporting.four_region_reporting import FOUR_REGION_GROUP_ORDER
from uqlab_core.run_artifacts import GROUP_NAMES

_GROUP_NAME_TO_CODE = {name: code for code, name in GROUP_NAMES.items()}

__all__ = [
    "DEFAULT_FOUR_REGION_PAIRWISE",
    "DIST_SIGNAL_COLS",
    "FOUR_REGION_GROUP_ORDER",
    "FOUR_REGION_PAIR_SECTIONS",
    "distribution_takeaway_lines",
    "all_distribution_signal_cols",
    "distribution_metric_ids",
    "distribution_signal_cols",
    "four_region_pairwise_auroc_report",
    "four_region_signal_group_confusion_report",
    "binary_signal_group_confusion",
    "group_mean_table",
    "pairwise_signal_contrasts",
    "pairwise_takeaway_line",
    "print_four_region_pairwise_auroc",
    "print_four_region_signal_group_confusion",
    "summarize_attribution_distribution",
]

DEFAULT_FOUR_REGION_PAIRWISE: tuple[tuple[str, str, str], ...] = (
    ("noisy_vs_sparse", "aleatoric_like", "epistemic_like"),
    ("clean_minus_noisy", "clean", "aleatoric_like"),
    ("ood_minus_noisy", "ood_like", "aleatoric_like"),
    ("sparse_minus_clean", "epistemic_like", "clean"),
    ("sparse_minus_ood", "epistemic_like", "ood_like"),
    ("clean_minus_ood", "clean", "ood_like"),
)

FOUR_REGION_PAIR_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Primary benchmark axis", ("noisy_vs_sparse",)),
    ("Clean / noisy contrasts", ("clean_minus_noisy",)),
    ("OOD / noisy contrasts", ("ood_minus_noisy",)),
    ("Sparse vs seen regions", ("sparse_minus_clean", "sparse_minus_ood")),
    ("Clean vs OOD", ("clean_minus_ood",)),
)

DIST_SIGNAL_COLS: tuple[str, ...] = (
    "attribution_entropy_dualxda",
    "attribution_participation_dualxda",
    "attribution_signed_split_dualxda",
    "attribution_variance_dualxda",
)

_DIST_SHORT_NAMES: dict[str, str] = {
    "attribution_entropy_dualxda": "entropy",
    "attribution_participation_dualxda": "participation",
    "attribution_signed_split_dualxda": "signed_split",
    "attribution_variance_dualxda": "variance",
    "attribution_entropy_graddot": "entropy_graddot",
    "attribution_participation_graddot": "participation_graddot",
    "attribution_entropy_ek_fak": "entropy_ek_fak",
    "attribution_participation_ek_fak": "participation_ek_fak",
    "coherence_dualxda": "coherence",
    "coherence_ek_fak": "coherence_ek_fak",
    "coherence_graddot": "coherence_graddot",
}


def distribution_signal_cols(backend: str) -> tuple[str, str]:
    """Registry column ids for entropy + participation on one backend."""
    key = str(backend)
    return (f"attribution_entropy_{key}", f"attribution_participation_{key}")


def distribution_metric_ids(backend: str) -> tuple[str, str]:
    """Alias for :func:`distribution_signal_cols`."""
    return distribution_signal_cols(backend)


def all_distribution_signal_cols(backends: Sequence[str]) -> list[str]:
    """Entropy + participation columns for each backend (deduped, order preserved)."""
    seen: set[str] = set()
    out: list[str] = []
    for backend in backends:
        for col in distribution_signal_cols(backend):
            if col not in seen:
                seen.add(col)
                out.append(col)
    return out


def summarize_attribution_distribution(
    df: pd.DataFrame,
    *,
    dist_cols: list[str],
    region_order: list[str],
    baseline_cols: list[str] | None = None,
    positive_group: str = "aleatoric_like",
    negative_group: str = "epistemic_like",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (group_stats, auroc_ranking) — no plotting."""
    present = [c for c in dist_cols if c in df.columns]
    group_stats = (
        df.groupby("group")[present]
        .agg(["mean", "std"])
        .reindex([g for g in region_order if g in df["group"].unique()])
    )

    pos_code = _GROUP_NAME_TO_CODE[positive_group]
    neg_code = _GROUP_NAME_TO_CODE[negative_group]
    mask = df["group"].isin([positive_group, negative_group])
    sub = df.loc[mask]
    group_t = torch.tensor(
        [_GROUP_NAME_TO_CODE[str(g)] for g in sub["group"]],
        dtype=torch.long,
    )
    n_pos = int((group_t == pos_code).sum().item())
    n_neg = int((group_t == neg_code).sum().item())
    skip_reason = auroc_skip_reason(n_pos, n_neg, axis=positive_group)

    metric_cols = [c for c in (*dist_cols, *(baseline_cols or [])) if c in df.columns]
    auroc_rows: list[dict[str, object]] = []
    for col in metric_cols:
        scores = torch.tensor(sub[col].values, dtype=torch.float32)
        auroc = binary_auroc_vs_group(
            scores,
            group_t,
            positive_group=pos_code,
            negative_group=neg_code,
        )
        row: dict[str, object] = {"signal": col, "auroc": auroc}
        if auroc is None and skip_reason:
            row["skip_reason"] = skip_reason
        auroc_rows.append(row)

    auroc_ranking = pd.DataFrame(auroc_rows).sort_values(
        "auroc", ascending=False, na_position="last"
    )
    return group_stats, auroc_ranking


def group_mean_table(group_stats: pd.DataFrame) -> pd.DataFrame:
    """Compact means table: rows = region, columns = short metric names."""
    if group_stats.empty:
        return pd.DataFrame()
    means = group_stats.xs("mean", axis=1, level=1)
    return means.rename(columns={c: _DIST_SHORT_NAMES.get(c, c) for c in means.columns})


def distribution_takeaway_lines(
    group_means: pd.DataFrame,
    auroc_ranking: pd.DataFrame,
    *,
    positive_group: str = "aleatoric_like",
    negative_group: str = "epistemic_like",
    baseline_col: str = "coherence_dualxda",
) -> list[str]:
    """Three-line interpretation template for notebook output."""
    lines: list[str] = []

    def _mean(group: str, col: str) -> float | None:
        if col not in group_means.columns or group not in group_means.index:
            return None
        val = group_means.loc[group, col]
        return float(val) if pd.notna(val) else None

    signed = "attribution_signed_split_dualxda"
    entropy = "attribution_entropy_dualxda"
    participation = "attribution_participation_dualxda"

    alea_signed = _mean(positive_group, signed)
    epi_signed = _mean(negative_group, signed)
    if alea_signed is not None and epi_signed is not None:
        ok = alea_signed >= epi_signed
        lines.append(
            f"signed_split mean: {positive_group}={alea_signed:.3f}, "
            f"{negative_group}={epi_signed:.3f} "
            f"({'as expected for noisy vs sparse' if ok else 'unexpected ordering'})."
        )

    alea_ent = _mean(positive_group, entropy)
    epi_ent = _mean(negative_group, entropy)
    alea_part = _mean(positive_group, participation)
    epi_part = _mean(negative_group, participation)
    if None not in (alea_ent, epi_ent, alea_part, epi_part):
        ent_ok = epi_ent >= alea_ent
        part_ok = epi_part >= alea_part
        lines.append(
            f"entropy / participation means highest on {negative_group} "
            f"({'yes' if ent_ok and part_ok else 'mixed'})."
        )

    baseline_auroc = None
    if baseline_col in auroc_ranking["signal"].values:
        baseline_auroc = auroc_ranking.loc[
            auroc_ranking["signal"] == baseline_col, "auroc"
        ].iloc[0]

    dist_ranking = auroc_ranking[
        auroc_ranking["signal"].isin(DIST_SIGNAL_COLS)
        & auroc_ranking["auroc"].notna()
    ]
    if not dist_ranking.empty:
        best = dist_ranking.iloc[0]
        best_label = _DIST_SHORT_NAMES.get(str(best["signal"]), str(best["signal"]))
        if baseline_auroc is not None and pd.notna(baseline_auroc):
            beats = float(best["auroc"]) > float(baseline_auroc)
            lines.append(
                f"Best distribution AUROC: {best_label} ({float(best['auroc']):.3f}) "
                f"vs {baseline_col} ({float(baseline_auroc):.3f}) "
                f"({'beats baseline' if beats else 'below baseline'})."
            )
        else:
            lines.append(
                f"Best distribution AUROC: {best_label} ({float(best['auroc']):.3f})."
            )
    elif (
        auroc_ranking["auroc"].isna().all()
        and "skip_reason" in auroc_ranking.columns
        and auroc_ranking["skip_reason"].notna().any()
    ):
        lines.append(f"AUROC skipped: {auroc_ranking['skip_reason'].dropna().iloc[0]}.")

    return lines[:3]


def _short_signal_columns(cols: list[str]) -> list[str]:
    return [_DIST_SHORT_NAMES.get(c, c) for c in cols]


def pairwise_signal_contrasts(
    df: pd.DataFrame,
    *,
    signal_cols: list[str],
    pairs: list[tuple[str, str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pairwise region contrasts per signal.

    Returns (mean_diff_table, auroc_table) indexed by pair label.
    Mean diff = mean(left_group) - mean(right_group).
    AUROC ranks left_group positives above right_group negatives.
    """
    pairs = list(pairs or DEFAULT_FOUR_REGION_PAIRWISE)
    present = [c for c in signal_cols if c in df.columns]
    short_cols = _short_signal_columns(present)

    mean_rows: list[dict[str, object]] = []
    auroc_rows: list[dict[str, object]] = []

    for label, left_group, right_group in pairs:
        left_df = df.loc[df["group"] == left_group]
        right_df = df.loc[df["group"] == right_group]
        n_left = len(left_df)
        n_right = len(right_df)

        mean_row: dict[str, object] = {"pair": label, "left": left_group, "right": right_group}
        auroc_row: dict[str, object] = dict(mean_row)

        if n_left == 0 or n_right == 0:
            reason = auroc_skip_reason(n_left, n_right, axis=left_group)
            for col, short in zip(present, short_cols, strict=True):
                mean_row[short] = None
                auroc_row[short] = None
            if reason:
                auroc_row["skip_reason"] = reason
            mean_rows.append(mean_row)
            auroc_rows.append(auroc_row)
            continue

        left_code = _GROUP_NAME_TO_CODE[left_group]
        right_code = _GROUP_NAME_TO_CODE[right_group]
        mask = df["group"].isin([left_group, right_group])
        sub = df.loc[mask]
        group_t = torch.tensor(
            [_GROUP_NAME_TO_CODE[str(g)] for g in sub["group"]],
            dtype=torch.long,
        )

        for col, short in zip(present, short_cols, strict=True):
            mean_row[short] = float(left_df[col].mean() - right_df[col].mean())
            scores = torch.tensor(sub[col].values, dtype=torch.float32)
            auroc = binary_auroc_vs_group(
                scores,
                group_t,
                positive_group=left_code,
                negative_group=right_code,
            )
            auroc_row[short] = auroc

        mean_rows.append(mean_row)
        auroc_rows.append(auroc_row)

    mean_diff = pd.DataFrame(mean_rows).set_index("pair")
    auroc_df = pd.DataFrame(auroc_rows).set_index("pair")
    value_cols = [c for c in short_cols if c in mean_diff.columns]
    auroc_out = auroc_df[value_cols].copy()
    if "skip_reason" in auroc_df.columns:
        auroc_out["skip_reason"] = auroc_df["skip_reason"]
    return mean_diff[value_cols], auroc_out


def pairwise_takeaway_line(
    mean_diff_table: pd.DataFrame,
    *,
    signal_short: str = "signed_split",
) -> str | None:
    """One-line summary: pair with largest absolute mean diff for a signal."""
    if mean_diff_table.empty or signal_short not in mean_diff_table.columns:
        return None
    series = mean_diff_table[signal_short].dropna()
    if series.empty:
        return None
    pair = series.abs().idxmax()
    value = float(series.loc[pair])
    return (
        f"Largest |{signal_short}| mean gap: {pair} ({value:+.4f}, left minus right)."
    )


def _pairwise_auroc_long_table(
    pair_auroc: pd.DataFrame,
    mean_diff: pd.DataFrame,
    *,
    lookup: dict[str, tuple[str, str]],
) -> pd.DataFrame:
    """Tidy pairwise AUROC + mean-diff table for CSV export."""
    rows: list[dict[str, object]] = []
    value_cols = [c for c in pair_auroc.columns if c not in {"skip_reason", "left_group", "right_group"}]
    for pair, auroc_row in pair_auroc.iterrows():
        left, right = lookup.get(str(pair), (None, None))
        skip = auroc_row.get("skip_reason")
        mean_row = mean_diff.loc[pair] if pair in mean_diff.index else None
        for signal in value_cols:
            rows.append(
                {
                    "pair": pair,
                    "left_group": left,
                    "right_group": right,
                    "signal": signal,
                    "auroc": auroc_row.get(signal),
                    "mean_diff_left_minus_right": (
                        float(mean_row[signal])
                        if mean_row is not None and signal in mean_row.index and pd.notna(mean_row[signal])
                        else None
                    ),
                    "skip_reason": skip if pd.isna(auroc_row.get(signal)) else None,
                }
            )
    return pd.DataFrame(rows)


def _pair_lookup(pairs: list[tuple[str, str, str]]) -> dict[str, tuple[str, str]]:
    return {label: (left, right) for label, left, right in pairs}


def print_four_region_pairwise_auroc(
    pair_auroc: pd.DataFrame,
    *,
    pairs: list[tuple[str, str, str]] | None = None,
    signals: Sequence[str] | None = None,
    title: str = "Pairwise AUROC (left group positive vs right group negative)",
) -> None:
    """Human-readable Step~6 log for clean / OOD / sparse pairwise axes."""
    pairs = list(pairs or DEFAULT_FOUR_REGION_PAIRWISE)
    lookup = _pair_lookup(pairs)
    signal_allow = set(signals) if signals is not None else None
    value_cols = [
        c
        for c in pair_auroc.columns
        if c not in {"skip_reason", "left_group", "right_group"}
        and (signal_allow is None or c in signal_allow)
    ]

    print(f"\n{title}")
    for section, pair_labels in FOUR_REGION_PAIR_SECTIONS:
        section_pairs = [p for p in pair_labels if p in pair_auroc.index]
        if not section_pairs:
            continue
        print(f"\n  [{section}]")
        for pair in section_pairs:
            left, right = lookup.get(pair, ("?", "?"))
            print(f"  {pair} ({left}+ vs {right}−):")
            row = pair_auroc.loc[pair]
            if "skip_reason" in pair_auroc.columns and pd.notna(row.get("skip_reason")):
                print(f"    — skipped: {row['skip_reason']}")
                continue
            for signal in value_cols:
                auroc = row[signal]
                if pd.isna(auroc):
                    continue
                print(f"    {signal:38s}  {float(auroc):.3f}")


def four_region_pairwise_auroc_report(
    df: pd.DataFrame,
    signal_cols: list[str],
    *,
    pairs: list[tuple[str, str, str]] | None = None,
    out_dir: Path | None = None,
    log: bool = True,
    log_profile: str | None = None,
    log_signals: Sequence[str] | None = None,
) -> dict[str, object]:
    """
    Pairwise region AUROC for clean / OOD / sparse contrasts.

    Returns ``mean_diff``, ``pair_auroc``, ``long_table``, and optional ``csv_path``.
    """
    from pathlib import Path as PathType

    pairs = list(pairs or DEFAULT_FOUR_REGION_PAIRWISE)
    lookup = _pair_lookup(pairs)
    mean_diff, pair_auroc = pairwise_signal_contrasts(
        df, signal_cols=signal_cols, pairs=pairs
    )

    meta = pd.DataFrame(
        [{"pair": label, "left_group": left, "right_group": right} for label, left, right in pairs]
    ).set_index("pair")
    pair_auroc = pair_auroc.join(meta, how="left")

    if log:
        from uqlab_core.evaluation.reporting.four_region_synthesis_profile import (
            SYNTHESIS_POOL_SIGNALS,
            is_synthesis_profile,
            synthesis_pairwise_pairs,
        )

        if is_synthesis_profile(log_profile):
            print_four_region_pairwise_auroc(
                pair_auroc,
                pairs=synthesis_pairwise_pairs(),
                signals=log_signals or list(SYNTHESIS_POOL_SIGNALS),
                title="Synthesis pool AUROC (Task~1 + aux axes)",
            )
        else:
            print_four_region_pairwise_auroc(
                pair_auroc,
                pairs=pairs,
                signals=log_signals,
            )

    long_table = _pairwise_auroc_long_table(pair_auroc, mean_diff, lookup=lookup)

    csv_path = None
    if out_dir is not None:
        out_dir = PathType(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "pairwise_auroc.csv"
        long_table.to_csv(csv_path, index=False)
        if log:
            print(f"\nSaved pairwise AUROC table: {csv_path}")

    return {
        "mean_diff": mean_diff,
        "pair_auroc": pair_auroc,
        "long_table": long_table,
        "csv_path": csv_path,
    }


def binary_signal_group_confusion(
    df: pd.DataFrame,
    signal: str,
    left_group: str,
    right_group: str,
    *,
    pair: str = "",
    rule: str = "median",
    seed: int = 42,
    train_fraction: float = 0.5,
    device: torch.device | None = None,
) -> dict[str, object]:
    """
  Binary confusion for assigning eval pools via a signal.

  ``left_group`` is the positive class. ``rule='median'`` uses the pooled median
  threshold on all samples in the pair; ``rule='linear'`` fits a 1D linear model
  on a balanced train split and reports counts on the held-out test split only.
    """
    from uqlab_core.evaluation.scoring import split_group_balanced_targets, train_signal_classifier

    if signal not in df.columns:
        raise KeyError(f"Signal column missing: {signal}")

    sub = df.loc[df["group"].isin([left_group, right_group])].copy()
    n_left = int((sub["group"] == left_group).sum())
    n_right = int((sub["group"] == right_group).sum())
    base: dict[str, object] = {
        "pair": pair or f"{left_group}_vs_{right_group}",
        "signal": signal,
        "left_group": left_group,
        "right_group": right_group,
        "rule": rule,
        "n_left": n_left,
        "n_right": n_right,
    }
    if n_left == 0 or n_right == 0:
        reason = auroc_skip_reason(n_left, n_right, axis=left_group)
        base.update(
            {
                "tp": None,
                "fp": None,
                "tn": None,
                "fn": None,
                "accuracy": None,
                "error_left": None,
                "error_right": None,
                "skip_reason": reason,
            }
        )
        return base

    scores = torch.tensor(sub[signal].to_numpy(), dtype=torch.float32)
    true_left = torch.tensor((sub["group"] == left_group).to_numpy(), dtype=torch.bool)

    if rule == "median":
        threshold = float(scores.median().item())
        pred_left = scores > threshold
        base["threshold"] = threshold
        eval_n_left = n_left
        eval_n_right = n_right
    elif rule == "linear":
        y = true_left.long()
        train_idx, test_idx = split_group_balanced_targets(
            y, seed=seed, train_fraction=train_fraction
        )
        dev = device or torch.device("cpu")
        x = scores.reshape(-1, 1)
        preds_test = train_signal_classifier(
            x[train_idx],
            y[train_idx],
            x[test_idx],
            device=dev,
        )
        pred_left = torch.zeros(len(sub), dtype=torch.bool)
        pred_left[test_idx] = preds_test == 1
        true_left = true_left[test_idx]
        pred_left = pred_left[test_idx]
        eval_n_left = int(true_left.sum().item())
        eval_n_right = int((~true_left).sum().item())
        base["n_evaluated_left"] = eval_n_left
        base["n_evaluated_right"] = eval_n_right
    else:
        raise ValueError(f"Unknown rule: {rule!r} (use 'median' or 'linear')")

    tp = int((pred_left & true_left).sum().item())
    fn = int((~pred_left & true_left).sum().item())
    fp = int((pred_left & ~true_left).sum().item())
    tn = int((~pred_left & ~true_left).sum().item())
    n_eval = tp + fn + fp + tn
    base.update(
        {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "n_evaluated_left": eval_n_left if rule == "median" else base.get("n_evaluated_left"),
            "n_evaluated_right": eval_n_right if rule == "median" else base.get("n_evaluated_right"),
            "accuracy": (tp + tn) / n_eval if n_eval else None,
            "error_left": fn / eval_n_left if eval_n_left else None,
            "error_right": fp / eval_n_right if eval_n_right else None,
            "skip_reason": None,
        }
    )
    if rule == "median":
        base["n_evaluated_left"] = eval_n_left
        base["n_evaluated_right"] = eval_n_right
    return base


def print_four_region_signal_group_confusion(
    confusion_table: pd.DataFrame,
    *,
    pairs: list[tuple[str, str, str]] | None = None,
    signals: list[str] | None = None,
    title: str = "Signal group confusion (left group = positive)",
) -> None:
    """Human-readable count-style log for median-rule (or linear) pool assignment."""
    pairs = list(pairs or DEFAULT_FOUR_REGION_PAIRWISE)
    lookup = _pair_lookup(pairs)
    if confusion_table.empty:
        print(f"\n{title}\n  (no rows)")
        return

    print(f"\n{title}")
    subset = confusion_table
    if signals:
        subset = subset.loc[subset["signal"].isin(signals)]

    for section, pair_labels in FOUR_REGION_PAIR_SECTIONS:
        section_rows = subset.loc[subset["pair"].isin(pair_labels)]
        if section_rows.empty:
            continue
        print(f"\n  [{section}]")
        for pair in pair_labels:
            pair_rows = section_rows.loc[section_rows["pair"] == pair]
            if pair_rows.empty:
                continue
            left, right = lookup.get(pair, ("?", "?"))
            for _, row in pair_rows.iterrows():
                if pd.notna(row.get("skip_reason")):
                    print(f"  {pair} | {row['signal']} — skipped: {row['skip_reason']}")
                    continue
                n_left = int(row["n_left"])
                n_right = int(row["n_right"])
                print(
                    f"  {pair} | {row['signal']} ({row['rule']}, {left}+ vs {right}−):"
                )
                print(
                    f"    true {left:16s} → pred {left:16s}  {int(row['tp']):3d}/{n_left}"
                )
                print(
                    f"    true {left:16s} → pred {right:16s}  {int(row['fn']):3d}/{n_left}"
                )
                print(
                    f"    true {right:16s} → pred {right:16s}  {int(row['tn']):3d}/{n_right}"
                )
                print(
                    f"    true {right:16s} → pred {left:16s}  {int(row['fp']):3d}/{n_right}"
                )
                if pd.notna(row.get("accuracy")):
                    print(f"    accuracy {float(row['accuracy']):.3f}")


def four_region_signal_group_confusion_report(
    df: pd.DataFrame,
    signals: list[str],
    *,
    pairs: list[tuple[str, str, str]] | None = None,
    out_dir: Path | None = None,
    rule: str = "median",
    log: bool = True,
    seed: int = 42,
) -> dict[str, object]:
    """Signal → eval-group confusion counts for each pair and signal."""
    pairs = list(pairs or DEFAULT_FOUR_REGION_PAIRWISE)
    present = [s for s in signals if s in df.columns]
    rows: list[dict[str, object]] = []
    for label, left_group, right_group in pairs:
        for signal in present:
            rows.append(
                binary_signal_group_confusion(
                    df,
                    signal,
                    left_group,
                    right_group,
                    pair=label,
                    rule=rule,
                    seed=seed,
                )
            )
    confusion_table = pd.DataFrame(rows)

    if log:
        print_four_region_signal_group_confusion(
            confusion_table, pairs=pairs, signals=present
        )

    csv_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "signal_group_confusion.csv"
        confusion_table.to_csv(csv_path, index=False)
        if log:
            print(f"\nSaved signal group confusion: {csv_path}")

    return {"confusion_table": confusion_table, "csv_path": csv_path}
