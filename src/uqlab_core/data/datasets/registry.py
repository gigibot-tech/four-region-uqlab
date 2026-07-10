"""Dataset registry, factory, protocol, noise helpers, and local stats."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

import numpy as np


# --- Protocol ---


@runtime_checkable
class ClassificationDatasetProtocol(Protocol):
    """Minimal interface for train/eval split and image-mode training."""

    @property
    def num_classes(self) -> int: ...

    @property
    def clean_labels(self) -> np.ndarray: ...

    @property
    def targets(self) -> list | np.ndarray: ...

    @property
    def noisy_labels(self) -> Optional[np.ndarray]: ...

    @property
    def noise_mask(self) -> Optional[np.ndarray]: ...

    @property
    def class_names(self) -> list[str]: ...

    def __len__(self) -> int: ...

    def get_image(self, index: int) -> Any: ...

    def inject_custom_noise(self, noise_percentage: float, seed: int = 42) -> None: ...


def dataset_clean_labels(dataset: Any) -> np.ndarray:
    """Resolve clean labels from protocol or legacy CIFAR wrappers."""
    if hasattr(dataset, "clean_labels"):
        return np.asarray(dataset.clean_labels)
    if hasattr(dataset, "cifar10"):
        return np.asarray(dataset.cifar10.targets)
    if hasattr(dataset, "mnist"):
        return np.asarray(dataset.mnist.targets)
    if hasattr(dataset, "fashion_mnist"):
        return np.asarray(dataset.fashion_mnist.targets)
    return np.asarray(dataset.targets)


def dataset_num_classes(dataset: Any) -> int:
    if hasattr(dataset, "num_classes"):
        return int(dataset.num_classes)
    return int(len(np.unique(dataset_clean_labels(dataset))))


# --- Load-time noise ---

DEFAULT_SYNTHETIC_NOISE_SEED = 42


class Cifar10nLoadMode(str, Enum):
    CLEAN_TRAIN = "clean_train"
    SYNTHETIC = "synthetic"
    HUMAN = "human"


def apply_synthetic_noise(
    dataset: Any,
    pct: float,
    seed: int = DEFAULT_SYNTHETIC_NOISE_SEED,
) -> None:
    if pct > 0.0:
        dataset.inject_custom_noise(noise_percentage=pct, seed=seed)


def resolve_cifar10n_load_mode(
    noise_type: str,
    aleatoric_noise_percentage: Optional[float],
) -> Cifar10nLoadMode:
    if aleatoric_noise_percentage is not None:
        if aleatoric_noise_percentage == 0.0:
            return Cifar10nLoadMode.CLEAN_TRAIN
        return Cifar10nLoadMode.SYNTHETIC
    from uqlab_core.data.datasets.loaders.cifar10n_loader import is_clean_training_noise_type

    if is_clean_training_noise_type(noise_type):
        return Cifar10nLoadMode.CLEAN_TRAIN
    return Cifar10nLoadMode.HUMAN


def load_cifar10n_dataset(
    *,
    root: str,
    noise_type: str,
    aleatoric_noise_percentage: Optional[float],
    train: bool,
    transform,
    download: bool,
    seed: int = DEFAULT_SYNTHETIC_NOISE_SEED,
) -> Any:
    from uqlab_core.data.datasets.loaders.cifar10n_loader import (
        CIFAR10NDataset,
        apply_clean_training_labels,
        normalize_noise_type,
    )

    mode = resolve_cifar10n_load_mode(noise_type, aleatoric_noise_percentage)
    alea = (
        float(aleatoric_noise_percentage)
        if aleatoric_noise_percentage is not None
        else None
    )

    if mode == Cifar10nLoadMode.CLEAN_TRAIN:
        dataset = CIFAR10NDataset(
            root=root,
            noise_type="clean_label",
            train=train,
            transform=transform,
            download=download,
        )
        apply_clean_training_labels(dataset)
        if alea is not None and alea > 0.0:
            apply_synthetic_noise(dataset, alea, seed=seed)
        return dataset

    if mode == Cifar10nLoadMode.SYNTHETIC:
        dataset = CIFAR10NDataset(
            root=root,
            noise_type="clean_label",
            train=train,
            transform=transform,
            download=download,
        )
        apply_clean_training_labels(dataset)
        apply_synthetic_noise(dataset, alea or 0.0, seed=seed)
        return dataset

    dataset = CIFAR10NDataset(
        root=root,
        noise_type=normalize_noise_type(noise_type),
        train=train,
        transform=transform,
        download=download,
    )
    return dataset


def apply_load_time_noise(
    dataset: Any,
    *,
    spec_name: str,
    aleatoric_noise_percentage: Optional[float],
    seed: int = DEFAULT_SYNTHETIC_NOISE_SEED,
) -> Any:
    """Apply synthetic uniform noise after a plain loader build (non-CIFAR-10N)."""
    if spec_name == "cifar10n":
        return dataset
    alea = (
        float(aleatoric_noise_percentage)
        if aleatoric_noise_percentage is not None
        else None
    )
    if alea is not None and alea > 0.0:
        apply_synthetic_noise(dataset, alea, seed=seed)
    return dataset


def normalize_noise_type(noise_type: str) -> str:
    from uqlab_core.data.datasets.loaders import cifar10n_loader

    return cifar10n_loader.normalize_noise_type(noise_type)


def is_clean_training_noise_type(noise_type: str) -> bool:
    from uqlab_core.data.datasets.loaders import cifar10n_loader

    return cifar10n_loader.is_clean_training_noise_type(noise_type)


# --- Registry ---

CIFAR10N_NOISE_OPTIONS = (
    "clean_label",
    "worse_label",
    "aggre_label",
    "random_label1",
    "random_label2",
    "random_label3",
)

SYNTHETIC_ONLY_NOISE = ("clean_label",)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    label: str
    short: str
    description: str
    num_classes: int
    default_root: str
    total_samples: int
    supports_human_noise: bool
    supports_synthetic_noise: bool
    image_shape: tuple[int, ...]
    noise_options: tuple[str, ...]


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "cifar10": DatasetSpec(
        name="cifar10",
        label="CIFAR-10 (original)",
        short="CIFAR-10",
        description=(
            "Standard torchvision CIFAR-10 — **clean, verified labels**. "
            "Paper sweeps (Fig. 3/4) inject synthetic label noise at train time."
        ),
        num_classes=10,
        default_root="./data/cifar10",
        total_samples=50_000,
        supports_human_noise=False,
        supports_synthetic_noise=True,
        image_shape=(3, 32, 32),
        noise_options=SYNTHETIC_ONLY_NOISE,
    ),
    "cifar10n": DatasetSpec(
        name="cifar10n",
        label="CIFAR-10N (human noisy labels)",
        short="CIFAR-10N",
        description=(
            "Same 50k images as CIFAR-10, but labels come from **human annotators** "
            "(Wei et al.). Choose a noise split below — not the same as synthetic sweep noise."
        ),
        num_classes=10,
        default_root="./data/cifar10n",
        total_samples=50_000,
        supports_human_noise=True,
        supports_synthetic_noise=True,
        image_shape=(3, 32, 32),
        noise_options=CIFAR10N_NOISE_OPTIONS,
    ),
    "mnist": DatasetSpec(
        name="mnist",
        label="MNIST (grayscale digits)",
        short="MNIST",
        description=(
            "Classic 28×28 grayscale digits (60k train). "
            "Fig. 4 label-noise sweeps use **synthetic** uniform noise only."
        ),
        num_classes=10,
        default_root="./data/mnist",
        total_samples=60_000,
        supports_human_noise=False,
        supports_synthetic_noise=True,
        image_shape=(1, 28, 28),
        noise_options=SYNTHETIC_ONLY_NOISE,
    ),
    "fashion_mnist": DatasetSpec(
        name="fashion_mnist",
        label="Fashion-MNIST (grayscale apparel)",
        short="Fashion-MNIST",
        description=(
            "28×28 grayscale clothing images (60k train), 10 classes. "
            "Drop-in MNIST replacement with **synthetic** uniform label noise."
        ),
        num_classes=10,
        default_root="./data/fashion_mnist",
        total_samples=60_000,
        supports_human_noise=False,
        supports_synthetic_noise=True,
        image_shape=(1, 28, 28),
        noise_options=SYNTHETIC_ONLY_NOISE,
    ),
}


def list_dataset_names() -> List[str]:
    return list(DATASET_SPECS.keys())


def get_dataset_spec(name: str) -> DatasetSpec:
    key = (name or "cifar10").lower()
    if key not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset: {name!r}. Available: {list_dataset_names()}")
    return DATASET_SPECS[key]


def resolve_data_root(
    dataset_name: str,
    *,
    paths: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
) -> Path:
    spec = get_dataset_spec(dataset_name)
    paths = paths or {}
    raw = paths.get("data_root") or paths.get("cifar10n_root") or spec.default_root
    root = Path(raw)
    if not root.is_absolute() and project_root is not None:
        root = project_root / root

    if spec.name in ("cifar10", "cifar10n") and project_root is not None:
        if not (root / "cifar-10-batches-py").exists():
            for alt in (
                project_root / "data" / "cifar10n",
                project_root / "data" / "cifar10",
            ):
                if (alt / "cifar-10-batches-py").exists():
                    return alt
    return root


def load_classification_dataset(
    name: str,
    *,
    root: Path | str,
    noise_type: str = "clean_label",
    aleatoric_noise_percentage: Optional[float] = None,
    train: bool = True,
    download: bool = True,
    transform=None,
) -> ClassificationDatasetProtocol:
    """Load a registered dataset with optional synthetic noise."""
    spec = get_dataset_spec(name)
    root_str = str(root)

    if spec.name == "cifar10":
        from uqlab_core.data.datasets.loaders.cifar10_loader import CIFAR10ClassificationDataset

        dataset = CIFAR10ClassificationDataset(
            root=root_str,
            train=train,
            transform=transform,
            download=download,
        )
        return apply_load_time_noise(
            dataset,
            spec_name=spec.name,
            aleatoric_noise_percentage=aleatoric_noise_percentage,
        )

    if spec.name == "cifar10n":
        return load_cifar10n_dataset(
            root=root_str,
            noise_type=noise_type,
            aleatoric_noise_percentage=aleatoric_noise_percentage,
            train=train,
            transform=transform,
            download=download,
        )

    if spec.name == "mnist":
        from uqlab_core.data.datasets.loaders.mnist_loader import MNISTDataset

        dataset = MNISTDataset(
            root=root_str,
            train=train,
            transform=transform,
            download=download,
        )
        return apply_load_time_noise(
            dataset,
            spec_name=spec.name,
            aleatoric_noise_percentage=aleatoric_noise_percentage,
        )

    if spec.name == "fashion_mnist":
        from uqlab_core.data.datasets.loaders.fashion_mnist_loader import FashionMNISTDataset

        dataset = FashionMNISTDataset(
            root=root_str,
            train=train,
            transform=transform,
            download=download,
        )
        return apply_load_time_noise(
            dataset,
            spec_name=spec.name,
            aleatoric_noise_percentage=aleatoric_noise_percentage,
        )

    raise ValueError(f"No loader registered for dataset {name!r}")


def compute_dataset_stats(
    dataset_name: str,
    noise_type: str = "clean_label",
    *,
    root: Optional[Path | str] = None,
    download: bool = False,
) -> Dict[str, Any]:
    """Compute stats locally (no backend required)."""
    spec = get_dataset_spec(dataset_name)
    root_path = Path(root) if root is not None else Path(spec.default_root)
    dataset = load_classification_dataset(
        dataset_name,
        root=root_path,
        noise_type=noise_type,
        train=True,
        download=download,
    )
    clean = dataset_clean_labels(dataset)
    total = len(dataset)
    if dataset.noise_mask is not None:
        noisy_samples = int(np.sum(dataset.noise_mask))
        noise_rate = float(getattr(dataset, "noise_rate", noisy_samples / max(total, 1)))
    else:
        noisy_samples = 0
        noise_rate = 0.0

    class_counts = {int(i): int(np.sum(clean == i)) for i in range(spec.num_classes)}
    noise_per_class: Dict[int, Dict[str, Any]] = {}
    for i in range(spec.num_classes):
        class_mask = clean == i
        if dataset.noise_mask is not None:
            class_noisy = int(np.sum(dataset.noise_mask[class_mask]))
        else:
            class_noisy = 0
        total_in_class = int(np.sum(class_mask))
        noise_per_class[i] = {
            "total": total_in_class,
            "noisy": class_noisy,
            "rate": float(class_noisy / total_in_class) if total_in_class > 0 else 0.0,
        }

    class_names = getattr(dataset, "class_names", None)
    if class_names is None and hasattr(dataset, "cifar10"):
        class_names = list(dataset.cifar10.classes)
    elif class_names is None:
        class_names = [str(i) for i in range(spec.num_classes)]
    else:
        class_names = list(class_names)

    return {
        "dataset_name": dataset_name,
        "total_samples": total,
        "num_classes": spec.num_classes,
        "noisy_samples": noisy_samples,
        "clean_samples": total - noisy_samples,
        "noise_rate": noise_rate,
        "noise_type": noise_type,
        "resolved_noise_type": getattr(dataset, "noise_type", noise_type),
        "class_distribution": class_counts,
        "noise_per_class": noise_per_class,
        "class_names": class_names,
        "source": "local",
    }
