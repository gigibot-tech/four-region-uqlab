#!/usr/bin/env python3
"""Regenerate four_region_benchmark.ipynb — 6 assignment steps, plain language."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "four_region_benchmark.ipynb"
STREAMLIT_NOTEBOOK = (
    Path(__file__).resolve().parents[2] / "uqlab-streamlit" / "notebooks" / "four_region_benchmark.ipynb"
)


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


CELLS = [
    md(
        """# Four-region uncertainty benchmark

Assignment walkthrough — **one section per step**. Change `DATASET` in step 1 and **Run All**.

| Step | What |
|------|------|
| 1 | Pick dataset (`load_classification_dataset`) |
| 2 | Four regions (noisy / sparse / clean / OOD) → `build_run_data` |
| 3 | Train classifier |
| 4 | Attribution — GradDot + DualXDA (score vector per test sample) |
| 5 | Uncertainty metrics + CSV |
| 6 | Do metrics separate the four regions? |
"""
    ),
    md(
        """## Step 1 — Pick your dataset

`DATASET` selects Fashion-MNIST (pixel MLP) or CIFAR-10 (ResNet-18).  
`load_classification_dataset(name)` is the shared loader — same call for any dataset in the registry.

`ctx` (from `setup_notebook`) holds what every later step needs:
- **root** — repo folder (configs + data live here)
- **device** — CPU or GPU
- **seed** — random seed for reproducibility
- **results_base** — where run outputs are saved
"""
    ),
    code(
        """from pathlib import Path
import sys

# Tell Python where uqlab_core lives (sibling uqlab-streamlit repo)
for base in (Path.cwd(), *Path.cwd().parents):
    src = base / "uqlab-streamlit" / "src"
    if (src / "uqlab_core").is_dir():
        sys.path.insert(0, str(src))
        break

DATASET = "fashion_mnist"  # or "cifar10"

from uqlab_core.data.datasets.registry import get_dataset_spec, load_classification_dataset
from uqlab_core.runner.notebook_run import setup_notebook
from uqlab_core.shared.config.classification import ExperimentConfig

ctx = setup_notebook(seed=42, reload_modules=False)

CONFIG_BY_DATASET = {
    "fashion_mnist": "configs/experiment/four_region_fashion_mlp.yaml",
    "cifar10": "configs/experiment/four_region_cifar_resnet.yaml",
}
RUN_NAME = {"fashion_mnist": "fashion_mlp", "cifar10": "cifar_resnet"}[DATASET]

config_path = ctx.root / CONFIG_BY_DATASET[DATASET]
cfg = ExperimentConfig.from_yaml(config_path)

raw_ds = load_classification_dataset(cfg.data.dataset_name, root=ctx.root / cfg.paths.data_root)
spec = get_dataset_spec(cfg.data.dataset_name)

print("Dataset:", cfg.data.dataset_name, f"({spec.num_classes} classes, {len(raw_ds)} samples)")
print("Model:", cfg.model.architecture)
print("Device:", ctx.device, "| Results:", ctx.results_base / RUN_NAME)
"""
    ),
    md(
        """## Step 2 — Four-region modification

Partition classes into four regions (assignment spec):

| Region | Classes | Effect |
|--------|---------|--------|
| **Noisy** | 0–3 | Flip 30% of labels → aleatoric uncertainty |
| **Sparse** | 4–5 | Keep 10% of training samples → epistemic uncertainty |
| **Clean** | 6–7 | Untouched baseline |
| **OOD** | 8–9 | Withheld from training → out-of-distribution at test |

`build_run_data(cfg, ctx.root, ...)` downloads data, applies the regions above, and returns **`bundle`** — train/eval tensors ready for step 3.
"""
    ),
    code(
        """from copy import deepcopy

from uqlab_core.data import build_run_data, describe_four_region_split
from uqlab_core.data.splits.four_region import DEFAULT_FOUR_REGION_PRESET

CLASS_REGIONS = {
    "noisy": {"classes": [0, 1, 2, 3], "label_flip_pct": 30.0, "train_fraction": 1.0},
    "sparse": {"classes": [4, 5], "train_fraction": 0.10},
    "clean": {"classes": [6, 7], "train_fraction": 1.0},
    "ood": {"classes": [8, 9], "train_fraction": 0.0},
}
assert CLASS_REGIONS == DEFAULT_FOUR_REGION_PRESET

cfg.data.partition_mode = "four_region"
cfg.data.class_regions = deepcopy(CLASS_REGIONS)

bundle = build_run_data(cfg, ctx.root, seed=ctx.seed, device=ctx.device)
run_dir = ctx.results_base / RUN_NAME
run_dir.mkdir(parents=True, exist_ok=True)

print("Split sizes:")
for label, count in describe_four_region_split(bundle.split_spec).items():
    print(f"  {label}: {count}")
"""
    ),
    md("## Step 3 — Train the classifier\n\n`train_classifier` builds the model from the config (MLP or ResNet-18) and trains on the modified training set in `bundle`."),
    code(
        """from uqlab_core.models.training import train_classifier

model, _ = train_classifier(cfg, bundle, ctx.device)
print("Training complete.")
"""
    ),
    md(
        """## Step 4 — Data attribution (GradDot + DualXDA)

An **attribution backend** is the method that scores how much each **training** sample influenced each **test** sample.

- **DualXDA** — always on
- **GradDot** — on by default (slow on CIFAR ResNet; set `ENABLE_GRADDOT = False` if needed)

Output: influence matrix shape `[n_test, n_train]` — one score per training sample, for each test sample.
"""
    ),
    code(
        """import torch

from uqlab_core.evaluation import collect_uncertainty_signals
from uqlab_core.evaluation.signals.catalog import AttributionBackend
from uqlab_core.runner.notebook_run import apply_attribution_backends

ENABLE_GRADDOT = False
ENABLE_EK_FAC = ctx.has_kronfluence

apply_attribution_backends(cfg, enable_graddot=ENABLE_GRADDOT, enable_ek_fac=ENABLE_EK_FAC)
print("Backends:", cfg.evaluation.attribution_backends)

eval_outputs = collect_uncertainty_signals(
    model, cfg, bundle, results_dir=run_dir, device=ctx.device,
)

zwischen = run_dir / "zwischen"
for backend in (AttributionBackend.DUALXDA, AttributionBackend.GRADDOT, AttributionBackend.EK_FAK):
    path = zwischen / f"02_influence_{backend.value}.pt"
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        shape = payload.get("shape") or list(payload["scores"].shape)
        print(f"{backend.value}: influence matrix {shape}  (test × train)")
"""
    ),
    md(
        """## Step 5 — Attribution-based uncertainty metrics

From each test sample's score vector we compute scalar metrics (see registry below), then write `per_sample_signals.csv`.
"""
    ),
    code(
        """import pandas as pd

from uqlab_core.evaluation import score_uncertainty_signals
from uqlab_core.evaluation.signals.catalog import METRIC_META

print("Metric glossary (from registry):")
for m in METRIC_META.values():
    if not m.id.startswith("inverse_") and m.id not in ("expected_entropy", "mutual_info", "inverse_logit_magnitude"):
        continue
    kind = "aleatoric" if m.aleatoric else "epistemic" if m.epistemic else "baseline"
    print(f"  {m.id:38s} {m.label:32s} [{kind}]")

eval_summary = score_uncertainty_signals(
    eval_outputs, bundle, results_dir=run_dir, device=ctx.device, seed=ctx.seed,
)

df = pd.read_csv(run_dir / "per_sample_signals.csv")
metric_cols = [c for c in df.columns if c.startswith("inverse_") or c in ("expected_entropy", "mutual_info")]
print("\\nPer-sample table (first rows):")
print(df[["group", *metric_cols[:6]]].head().to_string())

print("\\nAUROC (higher = better region separation):")
for row in eval_summary.get("auroc_rows", [])[:12]:
    print(" ", row)
"""
    ),
    md(
        """## Step 6 — Notebook analysis (not pipeline scoring)

Post-hoc tables and plots aligned with `four-region-step6-synthesis.tex`.

`report_profile="synthesis"` (default) logs headline Step 6 numbers only; `report_profile="full"` prints all pairwise axes, Spearman grids, and class ECDFs.

**Questions:**
- Do aleatoric metrics rise mainly for the **noisy** region?
- Do epistemic metrics rise mainly for the **sparse** region?
- How do **OOD** and **clean** compare?
"""
    ),
    code(
        """from uqlab_core.evaluation.reporting.four_region_analysis import analyze_four_region_run

analysis = analyze_four_region_run(
    run_dir,
    title_prefix=RUN_NAME,
    device=ctx.device if hasattr(ctx, "device") else None,
    enable_graddot=ENABLE_GRADDOT,
    enable_ek_fac=ENABLE_EK_FAC,
    report_profile="synthesis",  # "full" for exploratory diagnostics
)
df = analysis.df
out_dir = run_dir / "analysis" / "four_region_metrics"
print(f"Step 6 complete — {len(analysis.plot_paths)} plots under {out_dir}")
"""
    ),
    md("## Optional — both datasets in one shot\n\nBatch shortcut after you understand the steps above."),
    code(
        """# from uqlab_core.runner.notebook_run import default_four_region_runs, run_four_region_benchmark
# completed = run_four_region_benchmark(default_four_region_runs(ctx.root), ctx, enable_graddot=True)
"""
    ),
]


def main() -> None:
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    text = json.dumps(nb, indent=1)
    NOTEBOOK.write_text(text, encoding="utf-8")
    print("Wrote", NOTEBOOK)
    if STREAMLIT_NOTEBOOK.parent.is_dir():
        STREAMLIT_NOTEBOOK.write_text(text, encoding="utf-8")
        print("Wrote", STREAMLIT_NOTEBOOK)


if __name__ == "__main__":
    main()
