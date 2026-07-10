"""Model accuracy and class confusion per four-region eval pack."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from uqlab_core.evaluation.scoring import confusion_matrix
from uqlab_core.evaluation.reporting.four_region_reporting import FOUR_REGION_GROUP_ORDER
from uqlab_core.run_artifacts import GROUP_NAMES

__all__ = [
    "load_eval_sizes",
    "model_eval_pack_report",
    "pack_labels_dataframe_from_results",
]


def pack_labels_dataframe_from_results(
    predictions: torch.Tensor,
    clean_labels: torch.Tensor,
    group_codes: torch.Tensor,
) -> pd.DataFrame:
    """Build ``group`` + ``clean_label`` table from ``results.pt`` tensors."""
    lookup = {int(c): n for c, n in GROUP_NAMES.items()}
    return pd.DataFrame(
        {
            "group": [lookup[int(c)] for c in group_codes.long().flatten().tolist()],
            "clean_label": clean_labels.long().flatten().tolist(),
        }
    )


def load_eval_sizes(run_dir: Path) -> dict[str, int]:
    """Read ``eval_sizes`` from ``summary.json`` when present."""
    summary_path = Path(run_dir) / "summary.json"
    if not summary_path.is_file():
        return {}
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    sizes = summary.get("eval_sizes")
    return dict(sizes) if isinstance(sizes, dict) else {}


def model_eval_pack_report(
    run_dir: Path,
    *,
    eval_sizes: dict[str, int] | None = None,
    out_dir: Path | None = None,
    log: bool = True,
    log_profile: str | None = None,
) -> dict[str, Any]:
    """
    Per eval-pack model accuracy (pred argmax vs ``clean_label``) from ``results.pt``.

    Writes ``model_accuracy_by_pack.csv`` and ``model_class_confusion_{group}.csv``.
    """
    run_dir = Path(run_dir)
    results_path = run_dir / "results.pt"
    if not results_path.is_file():
        if log:
            print(f"\nModel eval-pack report skipped: no {results_path}")
        return {"skipped": True, "reason": "missing results.pt"}

    data = torch.load(results_path, map_location="cpu", weights_only=False)
    required = ("predictions", "eval_clean_labels", "eval_group_labels")
    missing = [key for key in required if key not in data]
    if missing:
        if log:
            print(f"\nModel eval-pack report skipped: results.pt missing {missing}")
        return {"skipped": True, "reason": f"missing keys: {missing}"}

    predictions = data["predictions"].long().flatten()
    clean_labels = data["eval_clean_labels"].long().flatten()
    group_codes = data["eval_group_labels"].long().flatten()
    eval_sizes = dict(eval_sizes or load_eval_sizes(run_dir))

    from uqlab_core.evaluation.reporting.four_region_synthesis_profile import (
        is_synthesis_profile,
        print_eval_pack_class_check,
        print_synthesis_pack_accuracy,
        verify_eval_pack_class_assignments,
    )

    synthesis_mode = is_synthesis_profile(log_profile)

    if out_dir is None:
        out_dir = run_dir / "analysis" / "four_region_metrics"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    accuracy_rows: list[dict[str, object]] = []
    confusion_paths: dict[str, Path] = {}
    num_classes = int(max(clean_labels.max().item(), predictions.max().item()) + 1)

    if log:
        if synthesis_mode:
            print("\nModel accuracy by eval pack (partition setup verification):")
        else:
            print("\nModel accuracy by eval pack (pred argmax vs clean_label):")

    pack_class_report: dict[str, Any] | None = None
    if synthesis_mode:
        pack_df = pack_labels_dataframe_from_results(predictions, clean_labels, group_codes)
        pack_class_report = verify_eval_pack_class_assignments(pack_df)
        signals_path = run_dir / "per_sample_signals.csv"
        if signals_path.is_file():
            signals_df = pd.read_csv(signals_path)
            if {"group", "clean_label"}.issubset(signals_df.columns):
                csv_report = verify_eval_pack_class_assignments(signals_df)
                if csv_report.get("ok") != pack_class_report.get("ok"):
                    pack_class_report["csv_mismatch"] = True
                    pack_class_report["ok"] = False
        if log:
            print_eval_pack_class_check(pack_class_report, log=True)

    for group_name in FOUR_REGION_GROUP_ORDER:
        code = next((c for c, n in GROUP_NAMES.items() if n == group_name), None)
        if code is None:
            continue
        mask = group_codes == code
        n = int(mask.sum().item())
        if n == 0:
            continue
        expected_n = eval_sizes.get(group_name)
        preds = predictions[mask]
        labels = clean_labels[mask]
        correct = int((preds == labels).sum().item())
        accuracy = correct / n
        accuracy_rows.append(
            {
                "group": group_name,
                "n": n,
                "n_expected": expected_n,
                "correct": correct,
                "incorrect": n - correct,
                "accuracy": accuracy,
            }
        )
        cm = confusion_matrix(num_classes, labels, preds)
        cm_df = pd.DataFrame(
            cm.numpy(),
            index=[f"true_{i}" for i in range(num_classes)],
            columns=[f"pred_{i}" for i in range(num_classes)],
        )
        cm_path = out_dir / f"model_class_confusion_{group_name}.csv"
        cm_df.to_csv(cm_path)
        confusion_paths[group_name] = cm_path

        denom = expected_n if expected_n is not None else n
        if log and not synthesis_mode:
            print(f"  {group_name:16s}  {correct:3d}/{denom}  ({accuracy:.1%})")

    accuracy_table = pd.DataFrame(accuracy_rows)
    accuracy_csv = out_dir / "model_accuracy_by_pack.csv"
    if not accuracy_table.empty:
        accuracy_table.to_csv(accuracy_csv, index=False)
        if log:
            if synthesis_mode:
                print_synthesis_pack_accuracy(accuracy_table)
            print(f"\nSaved model accuracy table: {accuracy_csv}")

    return {
        "skipped": False,
        "accuracy_table": accuracy_table,
        "accuracy_csv": accuracy_csv if not accuracy_table.empty else None,
        "confusion_paths": confusion_paths,
        "pack_class_report": pack_class_report,
    }
