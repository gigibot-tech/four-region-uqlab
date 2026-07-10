#!/usr/bin/env python3
"""Step 4: Four-region synthesis analysis, plots, and pack diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from uqlab_core.evaluation.reporting.four_region_analysis import analyze_four_region_run
from uqlab_core.shared.utils.classification import auto_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6 synthesis report for one run.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory (e.g. results/main/fashion_mlp)",
    )
    parser.add_argument("--title-prefix", default=None, help="Plot filename prefix")
    args = parser.parse_args()

    run_dir = (args.run_dir if args.run_dir.is_absolute() else SCRIPT_ROOT / args.run_dir).resolve()
    csv_path = run_dir / "per_sample_signals.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing {csv_path} (run metrics.py first)")

    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    title_prefix = args.title_prefix or meta.get("run_name") or run_dir.name

    device = auto_device("auto")
    print(f"Synthesis analysis → {run_dir}")
    analysis = analyze_four_region_run(
        run_dir,
        title_prefix=title_prefix,
        device=device,
        enable_graddot=False,
        enable_ek_fac=False,
        report_profile="synthesis",
        log=True,
    )
    print(f"Plots: {len(analysis.plot_paths)} files under {run_dir / 'analysis'}")
    if analysis.hi_pr_rho is not None:
        print(f"Task 2 ρ(H, label_disagreement) on noisy_region: {analysis.hi_pr_rho:.3f}")


if __name__ == "__main__":
    main()
