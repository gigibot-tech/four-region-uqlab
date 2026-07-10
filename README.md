# Four-region benchmark

> **Supervisor / paper review:** see [`script-version/`](script-version/) — four pipeline scripts (`train.py`, `attribution.py`, `metrics.py`, `evaluate.py`), README, and [`results.pdf`](script-version/results.pdf). That folder is self-contained for the agreed experiment.

Self-contained four-region uncertainty benchmark with a **vendored** [`uqlab_core`](src/uqlab_core).

## Quick start

**Notebook entry point:** [`notebooks/four_region_paper_flow.ipynb`](notebooks/four_region_paper_flow.ipynb) — run all cells after [Setup](#setup).

| Option | How |
|--------|-----|
| Full paper flow (default) | `RUN_NAMES = ["fashion_mlp", "cifar_resnet", "cifar_dinov2"]` |
| Single dataset | `RUN_NAMES = ["fashion_mlp"]` |
| Stronger training | `LEARNING_MODE = "stronger"` (24 epochs) |

[`notebooks/four_region_benchmark.ipynb`](notebooks/four_region_benchmark.ipynb) is a redirect stub only.

Optional single YAML run without a notebook:

```bash
python scripts/runners/run_fast_uncertainty_classification.py --config configs/experiment/four_region_fashion_mlp.yaml
```

Systematic validation sweeps (noise/sparsity grids) live in the sibling [uqlab-streamlit](../uqlab-streamlit) repo — see [`validation-sweeps.md`](../uqlab-streamlit/docs/features/validation-sweeps.md). List preset grids from here:

```bash
./scripts/list_sweep_presets.sh
```

Validate or repair notebook JSON (nbformat 5):

```bash
python scripts/validate_notebooks.py          # check only
python scripts/validate_notebooks.py --fix    # repair stream name / cell ids
python scripts/normalize_notebooks.py --write --clear-outputs   # after a local run
```

This repo runs **one partition point per notebook execution**.

## Setup

```bash
cd four-region-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# Optional: EK-FAC attribution backend
pip install -e ".[ek_fak]"
# Optional: DINOv2 runs in paper flow
pip install -e src/uqlab_core[dinov2]
```

`uqlab_core` lives in **`src/uqlab_core/`** (copied from [uqlab-streamlit](../uqlab-streamlit)). Re-sync after upstream changes:

```bash
./scripts/sync_uqlab_core.sh
```

Or set `UQLAB_STREAMLIT_ROOT` if the sibling path differs.

## Paper flow (`four_region_paper_flow.ipynb`)

Three YAML presets (`fashion_mlp`, `cifar_resnet`, `cifar_dinov2`), optional `LEARNING_MODE = "stronger"` (24 epochs, LR `5e-4`).

| Cell | What |
|------|------|
| 1 | `RUN_NAMES`, `LEARNING_MODE`, bootstrap `uqlab_core` |
| 2 | Train + eval all selected presets (`run_one_four_region_point`) |
| 3 | `analyze_four_region_run(report_profile="synthesis")` — pack class check, partition acc, Task 1/2 |

Outputs: `results/notebook_four_region_paper/<name>[_stronger]/`

Step 6 synthesis tables/plots align with `uqlab-streamlit/docs/features/four-region-step6-synthesis.tex`.

**Step 6 profiles:** `report_profile="synthesis"` (default) logs headline numbers + eval-pack class validation. `report_profile="full"` prints all pairwise axes, Spearman grids, and class ECDFs.

Precomputed Step 6 analysis ships in [`artifacts/notebook_four_region_paper_analysis.zip`](artifacts/notebook_four_region_paper_analysis.zip). Re-sync from uqlab-streamlit or extract locally:

```bash
./scripts/sync_paper_analysis.sh
# or, without uqlab-streamlit:
mkdir -p results/notebook_four_region_paper
unzip -q artifacts/notebook_four_region_paper_analysis.zip -d results/notebook_four_region_paper
```

## Configs

`configs/experiment/four_region_{fashion_mlp,cifar_resnet,cifar_dinov2}.yaml` — shared four-region class partition preset (Fashion-MNIST / CIFAR-10, classes 0–9 in four regions).

## Tests

```bash
pytest
```

Uses local `src/uqlab_core` on `PYTHONPATH` (see `pyproject.toml`).
