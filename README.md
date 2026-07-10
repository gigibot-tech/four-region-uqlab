# Four-region benchmark

Self-contained four-region uncertainty benchmark with a **vendored** [`uqlab_core`](src/uqlab_core).

| Notebook | Purpose |
|----------|---------|
| [`notebooks/four_region_benchmark.ipynb`](notebooks/four_region_benchmark.ipynb) | Assignment walkthrough — 6 steps, one dataset at a time |
| [`notebooks/four_region_paper_flow.ipynb`](notebooks/four_region_paper_flow.ipynb) | Paper flow — Fashion MLP + CIFAR ResNet + CIFAR DINOv2, default or stronger training |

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

## Notebook flows

### Assignment (`four_region_benchmark.ipynb`)

| Step | What |
|------|------|
| 1 | `DATASET` + `load_classification_dataset` + `ctx` |
| 2 | `CLASS_REGIONS` + `build_run_data` |
| 3 | `train_classifier` |
| 4 | Attribution (GradDot + DualXDA) |
| 5 | Registry metrics + `score_uncertainty_signals` |
| 6 | Box plots by eval pack |

Outputs: `results/four_region_benchmark/<name>/`

### Paper flow (`four_region_paper_flow.ipynb`)

Three YAML presets (`fashion_mlp`, `cifar_resnet`, `cifar_dinov2`), optional `LEARNING_MODE = "stronger"` (24 epochs, LR `5e-4`).

Outputs: `results/four_region_paper/<name>[_stronger]/`

Step 6 synthesis tables/plots align with `uqlab-streamlit/docs/features/four-region-step6-synthesis.tex`.

Precomputed Step 6 analysis (`analysis/four_region_metrics/`: `signal_group_confusion.csv`, `signal_spearman.csv`, `model_accuracy_by_pack.csv`, box plots) ships in [`artifacts/notebook_four_region_paper_analysis.zip`](artifacts/notebook_four_region_paper_analysis.zip). Re-sync from uqlab-streamlit or extract locally:

```bash
./scripts/sync_paper_analysis.sh
# or, without uqlab-streamlit:
mkdir -p results/notebook_four_region_paper
unzip -q artifacts/notebook_four_region_paper_analysis.zip -d results/notebook_four_region_paper
```

Paths match `results/notebook_four_region_paper/<run>/analysis/four_region_metrics/`.

## Configs

`configs/experiment/four_region_{fashion_mlp,cifar_resnet,cifar_dinov2}.yaml` — shared four-region class partition preset.

## Tests

```bash
pytest
```

Uses local `src/uqlab_core` on `PYTHONPATH` (see `pyproject.toml`).
