---
license: other
license_name: all-rights-reserved-private
library_name: pytorch
tags:
- uncertainty-quantification
- out-of-distribution
- fashion-mnist
- cifar-10
- resnet
- mc-dropout
- thesis
pretty_name: four-region-benchmark-checkpoints (private)
---

# four-region-benchmark-checkpoints (private)

Trained model checkpoints (`checkpoint.pt`) for the four-region benchmark. Each file sits at the same relative path as in the results dataset, [`gigibot/four-region-benchmark-results`](https://huggingface.co/gigibot/four-region-benchmark-results).

> **Private.** Do not make this repository public.

## Checkpoints

| Path | Model | Dataset |
|---|---|---|
| `results/notebook_four_region_paper/fashion_mlp/checkpoint.pt` | pixel MLP | Fashion-MNIST, default |
| `results/notebook_four_region_paper/fashion_mlp_stronger/checkpoint.pt` | pixel MLP | Fashion-MNIST, stronger |
| `results/notebook_four_region_paper/cifar_resnet/checkpoint.pt` | ResNet-18 (MC dropout) | CIFAR-10, default |
| `results/notebook_four_region_paper/cifar_dinov2/checkpoint.pt` | DINOv2 MLP head | CIFAR-10, default |
| `results/four_region_benchmark/fashion_mlp/checkpoint.pt` | pixel MLP | Fashion-MNIST, earlier run |
| `results/four_region_benchmark/cifar_resnet/checkpoint.pt` | ResNet-18 (MC dropout) | CIFAR-10, earlier run |

Six checkpoints in total. The stronger `cifar_resnet` and `cifar_dinov2` runs have no checkpoint on disk, so none is listed for them.

Each checkpoint is a PyTorch file. The config that produced it is in the matching run folder of the results dataset (`summary.json`, `training_data.config.json`).

## Loading

Log in with `hf auth login` using an account that has access, then:

```python
from huggingface_hub import hf_hub_download
import torch

path = hf_hub_download(
    "gigibot/four-region-benchmark-checkpoints",
    "results/notebook_four_region_paper/fashion_mlp/checkpoint.pt",
    repo_type="model",
)
state = torch.load(path, map_location="cpu")
```

Model classes are in `src/uqlab_core/` of the code repository.
