"""Audit ``zwischen/`` influence artifacts and backfill distribution signals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import torch

from uqlab_core.evaluation.signals.attribution_distribution import (
    compute_attribution_distribution_signals,
)
from uqlab_core.evaluation.reporting.attribution_distribution_summary import (
    distribution_metric_ids,
    distribution_signal_cols,
)

ATTRIBUTION_BACKENDS: tuple[str, ...] = ("dualxda", "graddot", "ek_fak")

__all__ = [
    "ATTRIBUTION_BACKENDS",
    "audit_zwischen_attribution",
    "backfill_distribution_signals_from_zwischen",
    "load_influence_matrix_from_zwischen",
    "print_zwischen_attribution_audit",
]


def load_influence_matrix_from_zwischen(run_dir: Path, backend: str) -> torch.Tensor | None:
    """Load ``zwischen/02_influence_{backend}.pt`` scores matrix or return None."""
    path = Path(run_dir) / "zwischen" / f"02_influence_{backend}.pt"
    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        scores = payload.get("scores")
        if scores is not None:
            return scores.float()
    if isinstance(payload, torch.Tensor):
        return payload.float()
    return None


def _influence_shape(matrix: torch.Tensor | None) -> list[int] | None:
    if matrix is None:
        return None
    return list(matrix.shape)


def audit_zwischen_attribution(
    run_dir: Path,
    *,
    backends: Sequence[str] = ATTRIBUTION_BACKENDS,
    csv_path: Path | None = None,
) -> dict[str, Any]:
    """
    Check ``zwischen`` influence files vs ``per_sample_signals.csv`` distribution columns.

    Returns per-backend dict with ``influence``, ``shape``, ``csv_entropy``,
    ``csv_participation``, ``needs_backfill``.
    """
    run_dir = Path(run_dir)
    csv_path = csv_path or (run_dir / "per_sample_signals.csv")
    csv_columns: set[str] = set()
    if csv_path.is_file():
        csv_columns = set(pd.read_csv(csv_path, nrows=0).columns)

    manifest_stages: list[str] = []
    manifest_path = run_dir / "zwischen" / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest_stages = [row["stage"] for row in json.loads(manifest_path.read_text())]
        except (json.JSONDecodeError, KeyError, TypeError):
            manifest_stages = []

    report: dict[str, Any] = {
        "manifest_stages": manifest_stages,
        "backends": {},
    }
    for backend in backends:
        entropy_col, participation_col = distribution_signal_cols(backend)
        matrix = load_influence_matrix_from_zwischen(run_dir, backend)
        has_influence = matrix is not None
        csv_entropy = entropy_col in csv_columns
        csv_participation = participation_col in csv_columns
        report["backends"][backend] = {
            "influence": has_influence,
            "shape": _influence_shape(matrix),
            "csv_entropy": csv_entropy,
            "csv_participation": csv_participation,
            "needs_backfill": has_influence and not (csv_entropy and csv_participation),
        }
    return report


def print_zwischen_attribution_audit(audit: dict[str, Any]) -> None:
    """Human-readable zwischen / CSV distribution column audit."""
    print("\nZwischen attribution audit (influence matrix vs CSV distribution cols):")
    stages = audit.get("manifest_stages") or []
    if stages:
        influence_stages = [s for s in stages if s.startswith("02_influence_")]
        print(f"  manifest influence stages: {', '.join(influence_stages) or '(none)'}")
    for backend, info in (audit.get("backends") or {}).items():
        shape = info.get("shape")
        shape_s = str(shape) if shape else "missing"
        ent = "yes" if info.get("csv_entropy") else "no"
        part = "yes" if info.get("csv_participation") else "no"
        suffix = " → backfill in Step 6" if info.get("needs_backfill") else ""
        print(f"  {backend:8s}  influence {shape_s}  | CSV entropy: {ent}  participation: {part}{suffix}")


def backfill_distribution_signals_from_zwischen(
    run_dir: Path,
    backends: Sequence[str],
    df: pd.DataFrame | None = None,
    *,
    log: bool = True,
) -> pd.DataFrame:
    """
    Add ``attribution_entropy_{backend}`` / ``attribution_participation_{backend}`` from
    ``zwischen/02_influence_{backend}.pt`` when missing from the dataframe.
    """
    run_dir = Path(run_dir)
    if df is None:
        from uqlab_core.evaluation.reporting.four_region_reporting import (
            four_region_signals_dataframe,
        )

        df = four_region_signals_dataframe(run_dir)
    out = df.copy()
    added: list[str] = []

    for backend in backends:
        entropy_col, participation_col = distribution_signal_cols(backend)
        if entropy_col in out.columns and participation_col in out.columns:
            continue
        matrix = load_influence_matrix_from_zwischen(run_dir, backend)
        if matrix is None:
            if log:
                print(f"  backfill skipped {backend}: no zwischen influence file")
            continue
        if int(matrix.shape[0]) != len(out):
            raise ValueError(
                f"Backfill {backend}: influence rows {matrix.shape[0]} != "
                f"per_sample_signals rows {len(out)}"
            )
        dist = compute_attribution_distribution_signals(matrix)
        out[entropy_col] = dist["entropy"].numpy()
        out[participation_col] = dist["participation"].numpy()
        added.extend([entropy_col, participation_col])
        if log:
            print(f"  backfilled {entropy_col}, {participation_col} from zwischen")

    if log and not added:
        print("  distribution backfill: all requested columns already present")
    return out
