# Notebooks

Run the notebooks in this folder from top to bottom. Each one finds the repo root itself
(via `bootstrap_uqlab.py`), so it works from `notebooks/` or from the repo root.

| Notebook | What it does | Needs |
|---|---|---|
| `four_region_paper_flow.ipynb` | the paper flow: train and evaluate Fashion MLP, CIFAR ResNet-18 and CIFAR DINOv2 on the four-region partition, then the Step 6 analysis | a GPU or Apple MPS (the last run used `mps`) |
| `four_region_benchmark.ipynb` | redirect only, kept so old links still open. Points to the paper flow | nothing |

Sections of `four_region_paper_flow.ipynb`:

1. **Setup**: imports, device, seed, `RUN_NAMES`, `LEARNING_MODE`.
2. **Train and evaluate each run**: one `uqlab_core` call chain per preset.
3. **Step 6 analysis**: plots and tables per run.

The notebook calls the objects in `src/uqlab_core/`. Its only own function is the per-run glue
(`run_one_four_region_point`); it defines no model or metric. The markdown cells say what each step writes.

## Settings

| Setting | Where | Values |
|---|---|---|
| `RUN_NAMES` | cell 1 | any subset of `fashion_mlp`, `cifar_resnet`, `cifar_dinov2` |
| `LEARNING_MODE` | cell 1 | `"default"` (12 epochs, YAML learning rate) or `"stronger"` (24 epochs at `5e-4`) |
| `ENABLE_GRADDOT` | cell 1 | `False` by default; GradDot is slow on a Mac |

## Where the results go

| Folder | Status | Contents |
|---|---|---|
| `results/notebook_four_region_paper/` | current, written by the notebook | `<run>[_stronger]/` with checkpoint, summaries, per-sample CSVs and `analysis/` |
| `results/four_region_benchmark/` | earlier run, before the paper flow notebook | `fashion_mlp/`, `cifar_resnet/`; same layout. Kept for comparison, not used by the notebook |
| `script-version/results/main/` | supervisor deliverable | `fashion_mlp/`, `cifar_resnet/`, bundled with `script-version/results.pdf` |
| `artifacts/notebook_four_region_paper_analysis.zip` | snapshot of the `analysis/` folders | see [`../artifacts/README.md`](../artifacts/README.md) |

`results/` is in `.gitignore`. Only the code, the notebook, the zip and `script-version/` are tracked.

## The same without a notebook

`script-version/` runs the same experiment as scripts (`train.py`, `attribution.py`, `metrics.py`,
`evaluate.py`). See [`../script-version/README.md`](../script-version/README.md).

## Old names

| Now | Before |
|---|---|
| `four_region_paper_flow.ipynb` | `four_region_benchmark.ipynb` (the full flow used to live there; the file is now a redirect) |

## Maintenance

- `scripts/validate_notebooks.py` checks the notebook JSON with nbformat. Add `--fix` to repair stream outputs.
- `scripts/sync_paper_analysis.sh` copies the `analysis/` folders from the uqlab-streamlit checkout and rebuilds the zip.
- `scripts/sync_uqlab_core.sh` re-copies `src/uqlab_core/` from the sibling repo.
