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
**Attribution:** DualXDA influence matrix → distribution signals \(H_i\) (attribution entropy), \(\mathrm{PR}_i\) (participation ratio), \(C_i^{(k)}\) (coherence, top-\(k{=}10\)).

## Reproduce

From this directory (`script-version/`):

```bash
# Fashion-MNIST
python3 train.py --dataset fashion_mnist --run-name fashion_mlp
python3 attribution.py --run-dir results/main/fashion_mlp
python3 metrics.py --run-dir results/main/fashion_mlp
python3 evaluate.py --run-dir results/main/fashion_mlp

# CIFAR-10
python3 train.py --dataset cifar10 --run-name cifar_resnet
python3 attribution.py --run-dir results/main/cifar_resnet
python3 metrics.py --run-dir results/main/cifar_resnet
python3 evaluate.py --run-dir results/main/cifar_resnet
```

Requires Python 3.10+, PyTorch, and dependencies from the parent repo (`pip install -e ..` or `PYTHONPATH=../src`). Dataset configs live in `../configs/experiment/`.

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
