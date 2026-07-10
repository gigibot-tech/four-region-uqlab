# Data layer (`uqlab_core.data`)

**Start here:**

```python
from uqlab.data import build_run_data

bundle = build_run_data(config, project_root, seed=seed)
# bundle.dataset, bundle.split_spec, bundle.data_pack → runner
```

`uqlab.data` is a compatibility shim — implementation lives in this package.

## Pipeline (2-hop)

[`buildData.py`](buildData.py) — plan then materialize:

```
build_run_data
  ├─ plan_run_data        — config → RunDataPlan (dataset + splits + input_mode)
  └─ materialize_run_data — plan → RunDataPacks (embeddings or images)
```

```mermaid
flowchart LR
  YAML[ExperimentConfig] --> plan[plan_run_data]
  plan --> RDP[RunDataPlan]
  RDP --> mat[materialize_run_data]
  mat --> bundle[RunDataBundle]
  mat -->|images| runInput[datasets/run_input.py]
  mat -->|embeddings| din[feature_extractors.py]
```

Legacy aliases: `prepare_experiment_data` → `plan_run_data`; `prepare_run_data_context` → `materialize_run_data`.

## Public API (`from uqlab.data import …`)

| Symbol | Purpose |
|--------|---------|
| `build_run_data` | **Start here** — full pipeline |
| `plan_run_data` | Advanced: dataset + splits only |
| `materialize_run_data` | Advanced: plan → torch packs |
| `RunDataPlan` | Plan carrier (dataset, splits, input_mode) |
| `RunDataBundle` | Result: dataset, split_spec, data_pack, ctx |
| `SplitSpec` | Train/eval index pools (for logging/tests) |
| `describe_four_region_split` | Per-pool eval counts for four-region runs |

Advanced symbols (`step1_load_dataset_and_splits`, `prepare_run_data_context`, …) live in [`buildData.py`](buildData.py).

## Subpackages

| Folder | Role |
|--------|------|
| [`datasets/registry.py`](datasets/registry.py) | **Registry + factory** — protocol, noise helpers, `load_classification_dataset` |
| [`datasets/loaders/`](datasets/loaders/) | Private torchvision loaders (do not import) |
| [`splits/four_region.py`](splits/four_region.py) | **Four-region benchmark** — noisy/sparse/clean/OOD |
| [`splits/experiment_loader.py`](splits/experiment_loader.py) | Legacy splits + `SplitSpec` + DINO feature cache |
| [`datasets/run_input.py`](datasets/run_input.py) | Image transforms + `ClassificationImageDataset` + image packs |
| [`buildData.py`](buildData.py) | `plan_run_data` → `materialize_run_data` → `build_run_data` |

## Datasets — registry only

```python
from uqlab.data.datasets import load_classification_dataset

dataset = load_classification_dataset("cifar10n", root=path, noise_type="worse_label")
```

Do **not** import from `datasets/loaders/` — those modules are private implementation details.

## Four-region mode

Set in YAML:

```yaml
data:
  partition_mode: four_region
  class_regions: { ... }  # optional; see DEFAULT_FOUR_REGION_PRESET
```

### Region semantics (CIFAR-10 default)

| Region | Classes | Train policy | Simulates | Eval `group` label |
|--------|---------|--------------|-----------|-------------------|
| **Noisy** | 0–3 | Full train; **30% label flip** | Aleatoric uncertainty | `aleatoric_like` |
| **Sparse** | 4–5 | **10%** of training samples | Epistemic uncertainty | `epistemic_like` |
| **Clean** | 6–7 | Full train; no noise | Low-uncertainty baseline | `clean` |
| **OOD** | 8–9 | **Withheld** from training | Out-of-distribution at test | `ood_like` |

Preset definition: [`DEFAULT_FOUR_REGION_PRESET`](splits/four_region.py).

### Region → eval pack mapping

At split time (:func:`build_four_region_split` in [`four_region.py`](splits/four_region.py)):

| YAML region | Eval pack field | Purpose at scoring time | `per_sample_signals.csv` group |
|-------------|-----------------|-------------------------|--------------------------------|
| noisy | `aleatoric_eval_indices` | Test samples with **flipped** labels | `aleatoric_like` |
| sparse | `epistemic_eval_indices` | Test samples from **under-trained** classes | `epistemic_like` |
| clean | `clean_eval_indices` | Held-out **clean-region** baseline (YAML `clean` classes only) | `clean` |
| ood | `ood_eval_indices` | Classes **never seen** in training | `ood_like` |

```mermaid
flowchart LR
  classes[class_regions YAML] --> validate[validate_class_regions]
  validate --> noise[inject_class_label_noise on noisy]
  noise --> sample[build_four_region_split]
  sample --> pools[clean / aleatoric / epistemic / ood eval packs]
```

Every class `0 … num_classes-1` must appear in exactly one region (`validate_class_regions`).

## Further reading

- [`docs/features/data-pipeline.md`](../../../docs/features/data-pipeline.md) — YAML → artifacts walkthrough
- [`docs/features/four-region-notebook.md`](../../../docs/features/four-region-notebook.md) — notebook benchmark flow
- [`docs/features/dataset-plugin.md`](../../../docs/features/dataset-plugin.md) — adding datasets via registry
- [`docs/features/PAPER_FLOW.md`](../../../docs/features/PAPER_FLOW.md) — full run API map
