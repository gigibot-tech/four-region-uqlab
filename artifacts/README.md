# Artifacts

`notebook_four_region_paper_analysis.zip` is a snapshot of the Step 6 `analysis/` folders from the paper-flow runs.
It holds the plots and tables only, not checkpoints, per-sample CSVs or caches.

## Runs in the zip

| Folder in the zip | Learning mode | Source |
|---|---|---|
| `fashion_mlp/analysis/` | default (12 epochs) | `results/notebook_four_region_paper/fashion_mlp/` |
| `fashion_mlp_stronger/analysis/` | stronger (24 epochs at `5e-4`) | `results/notebook_four_region_paper/fashion_mlp_stronger/` |
| `cifar_resnet/analysis/` | default | `results/notebook_four_region_paper/cifar_resnet/` |
| `cifar_resnet_stronger/analysis/` | stronger | `results/notebook_four_region_paper/cifar_resnet_stronger/` |
| `cifar_dinov2_stronger/analysis/` | stronger | `results/notebook_four_region_paper/cifar_dinov2_stronger/` |

Each `analysis/four_region_metrics/` folder has the per-group distribution plots, ECDFs, the pairwise AUROC and
signal-correlation CSVs, the class confusion CSVs, and the threshold fractions.

## How it is made

```bash
scripts/sync_paper_analysis.sh
```

The script copies the five `analysis/` trees from the uqlab-streamlit checkout (set `UQLAB_STREAMLIT_ROOT` if it is
not next to this repo), then rebuilds the zip. Run it after the paper-flow notebook has finished.

## Not in the zip

- `cifar_dinov2` (default mode) has no `analysis/` in the zip. Its default-mode results are still in `results/`.
- Checkpoints, `results.pt` and `per_sample_signals.csv` stay under `results/`, which is gitignored.
