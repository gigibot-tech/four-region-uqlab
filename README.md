# Four-region benchmark

Standalone extract from [uqlab-streamlit](../uqlab-streamlit) for the assignment flow:

- **Notebook:** `notebooks/four_region_benchmark.ipynb`
- **Runs:** Fashion-MNIST + `pixel_mlp`, CIFAR-10 + `resnet18_mcdropout`
- **Partition:** four regions (noisy / sparse / clean / OOD)
- **Signals:** DualXDA + optional GradDot + optional EK-FAC (`ENABLE_GRADDOT` / `ENABLE_EK_FAC` in notebook cell 2)

## Layout

```
four-region-benchmark/
├── notebooks/four_region_benchmark.ipynb
├── configs/experiment/          # YAML presets (mirror notebook RUNS)
├── scripts/runners/             # CLI equivalent of the notebook
├── src/uqlab/                   # ML pipeline (notebook + CLI closure)
├── tests/                       # reporting + runner smoke tests (no orchestrator)
└── docs/features/               # protocol + attribution artifacts
```

`uqlab_orchestrator/` is **not** shipped by default — it is only for validation sweeps and YAML wizard tests upstream, not the notebook.

## Setup

```bash
cd four-region-benchmark
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Or without install (matches notebook):

```bash
export PYTHONPATH=src
jupyter notebook notebooks/four_region_benchmark.ipynb
```

## CLI (same configs as notebook)

```bash
PYTHONPATH=src python scripts/runners/run_fast_uncertainty_classification.py \
  --config configs/experiment/four_region_fashion_mlp.yaml

PYTHONPATH=src python scripts/runners/run_fast_uncertainty_classification.py \
  --config configs/experiment/four_region_cifar_resnet.yaml
```

## Outputs

Each run writes under `results/four_region_benchmark/<name>/`:

- `per_sample_signals.csv` — per-eval-sample metrics + `group`
- `zwischen/02_influence_*.pt` — full `[n_eval, n_train]` attribution matrices
- `analysis/four_region_metrics/` — box plots per metric (notebook cell 3)

See `docs/features/ATTRIBUTION_ARTIFACTS.md`.

## Provenance

Subset of `uqlab-streamlit` — only modules reachable from the notebook (+ CLI).

**Not included:** `ui_components/`, `uqlab_orchestrator/`, Streamlit backend, `.specify/`, nested `.git/`, etc.

Re-sync from upstream (default = notebook-only):

```bash
python scripts/build_subset.py --upstream ../uqlab-streamlit
```

Include orchestrator + validation tests (upstream parity):

```bash
python scripts/build_subset.py --with-tests --upstream ../uqlab-streamlit
```

Typical size: **~67 Python files** under `src/` (~120 files total with notebook, configs, tests).
