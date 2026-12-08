---
license: other
license_name: all-rights-reserved-private
tags:
- out-of-distribution
- uncertainty-quantification
- attribution
- influence-functions
- fashion-mnist
- cifar-10
- thesis
pretty_name: four-region-benchmark-results (private)
---

# four-region-benchmark-results (private)

Per-run results of the four-region benchmark: training summaries, per-sample uncertainty and attribution signals, Step 6 analysis plots and tables, and the analysis zip.

> **Private.** Do not make this repository public. The results are derived from public image benchmarks (Fashion-MNIST, CIFAR-10); check the upstream terms before redistributing.

## Experiment

Ten classes are split into four regions (seed 42, 200 evaluation images per region): **noisy** (classes 0–3, 30% label flips, aleatoric stress), **sparse** (classes 4–5, 10% of training rows, epistemic stress), **clean** (classes 6–7, in-distribution baseline) and **OOD** (classes 8–9, withheld from training). Runs: `fashion_mlp` (pixel MLP), `cifar_resnet` (ResNet-18 with MC dropout) and `cifar_dinov2` (DINOv2 MLP head). Learning modes: `default` (12 epochs) and `stronger` (24 epochs at 5e-4, suffix `_stronger`).

## Contents

| Path | What it is |
|---|---|
| `results/notebook_four_region_paper/<run>[_stronger]/` | Current runs from `notebooks/four_region_paper_flow.ipynb`: `summary.json`, `summary.md`, `per_sample_signals.csv`, `training_data.csv`, `signal_formulas.json`, `results.pt`, `cache/`, `zwischen/`, `analysis/`. |
| `results/four_region_benchmark/<run>/` | Earlier runs (`fashion_mlp`, `cifar_resnet`), same layout. Kept for comparison. |
| `script-version/results/main/<run>/` | Bundled outputs of the supervisor deliverable in `script-version/`, with `config.yaml` and `run_meta.json`. |
| `artifacts/notebook_four_region_paper_analysis.zip` | Zip of the `analysis/` folders of five runs. |

Checkpoints (`checkpoint.pt`) are not in this repository. They are in [`gigibot/four-region-benchmark-checkpoints`](https://huggingface.co/gigibot/four-region-benchmark-checkpoints) (private model repository) at the same relative paths.

## Loading

Log in with `hf auth login` using an account that has access, then:

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    "gigibot/four-region-benchmark-results",
    "results/notebook_four_region_paper/fashion_mlp/summary.json",
    repo_type="dataset",
)
```

Use `snapshot_download(..., allow_patterns="results/notebook_four_region_paper/fashion_mlp/*")` to fetch a whole run.

## Related

- Checkpoints: [`gigibot/four-region-benchmark-checkpoints`](https://huggingface.co/gigibot/four-region-benchmark-checkpoints) (private model repository).
- Code: `four-region-benchmark` repository (`notebooks/four_region_paper_flow.ipynb`, `script-version/`, `src/uqlab_core/`).
