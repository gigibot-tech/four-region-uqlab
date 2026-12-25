# Four-region experiment (script version)

Self-contained pipeline for the agreed four-region benchmark on **Fashion-MNIST** and **CIFAR-10**. Open this folder only to review or reproduce the experiment.

Full write-up (setup, equations, plots, interpretation): **[`results.pdf`](results.pdf)**

## Experiment

Ten classes are split into four regions (seed **42**, **200** eval images per region):

| Region | Classes | Training | Eval pack | Role |
|--------|---------|----------|-----------|------|
| Noisy | 0–3 | 30% label flips, full train rows | `aleatoric_like` | Aleatoric stress |
| Sparse | 4–5 | 10% train rows only | `epistemic_like` | Epistemic stress |
| Clean | 6–7 | Full training | `clean` | In-distribution baseline |
| OOD | 8–9 | No training (withheld) | `ood_like` | Out-of-distribution |

**Main runs:** `fashion_mlp` (pixel MLP, 12 epochs) and `cifar_resnet` (ResNet-18, 12 epochs).  
Use `--learning-mode stronger` for 24 epochs @ `5e-4` (notebook `LEARNING_MODE="stronger"`). Batch size comes from each YAML (Fashion 256, CIFAR 128).  
**Attribution:** DualXDA influence matrix → distribution signals \(H_i\) (attribution entropy), \(\mathrm{PR}_i\) (participation ratio), \(C_i^{(k)}\) (coherence, top-\(k{=}10\)).

**Predictive (MC dropout):** \(H_{\mathrm{tot}} = H_{\mathrm{alea}} + I_{\mathrm{epi}}\) where `expected_entropy` = aleatoric and `mutual_info` = epistemic (see `results.pdf` §MC-dropout and Appendix A).

## Setup

From this directory (`script-version/`):

```bash
uv sync
```

This creates `.venv/` and installs PyTorch plus vendored [`uqlab-core`](../src/uqlab_core/) (editable). Python **3.11–3.13** required.

Run scripts with `uv run python …` (or `source .venv/bin/activate` then `python`).

## Reproduce

```bash
# Fashion-MNIST
uv run python train.py --dataset fashion_mnist --run-name fashion_mlp
uv run python attribution.py --run-dir results/main/fashion_mlp
uv run python metrics.py --run-dir results/main/fashion_mlp
uv run python evaluate.py --run-dir results/main/fashion_mlp

# CIFAR-10
uv run python train.py --dataset cifar10 --run-name cifar_resnet
uv run python attribution.py --run-dir results/main/cifar_resnet
uv run python metrics.py --run-dir results/main/cifar_resnet
uv run python evaluate.py --run-dir results/main/cifar_resnet
```

Dataset configs: [`../configs/experiment/`](../configs/experiment/). Pre-bundled outputs are under [`results/main/`](results/main/) if you skip training.

## Reproduce (without uv)

```bash
cd ..
uv sync   # or: pip install -e src/uqlab_core
cd script-version
PYTHONPATH=../src uv run python train.py --dataset fashion_mnist
```

## Scripts

| File | Input | Output |
|------|--------|--------|
| `train.py` | Dataset YAML | `results/main/<run>/checkpoint.pt`, `config.yaml` |
| `attribution.py` | Trained run dir | `zwischen/02_influence_dualxda.pt`, cached signal table |
| `metrics.py` | Run dir after attribution | `per_sample_signals.csv`, AUROC summary |
| `evaluate.py` | Run dir after metrics | Box plots, synthesis tables under `analysis/` |

## Bundled results

Pre-computed main runs are under [`results/main/`](results/main/) (`fashion_mlp`, `cifar_resnet`): summaries, CSVs, and figures cited in `results.pdf`.

## Implementation note

These scripts call vendored code in [`../src/uqlab_core/`](../src/uqlab_core/). Reviewers should start here; the parent repository notebook and framework folders are optional developer tooling.
