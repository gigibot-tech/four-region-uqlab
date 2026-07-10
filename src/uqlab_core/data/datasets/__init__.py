"""Dataset I/O — registry + factory (``load_classification_dataset``)."""

from uqlab_core.data.datasets.registry import (
    ClassificationDatasetProtocol,
    DATASET_SPECS,
    DatasetSpec,
    compute_dataset_stats,
    dataset_clean_labels,
    dataset_num_classes,
    get_dataset_spec,
    is_clean_training_noise_type,
    list_dataset_names,
    load_classification_dataset,
    normalize_noise_type,
    resolve_data_root,
)

__all__ = [
    "ClassificationDatasetProtocol",
    "DATASET_SPECS",
    "DatasetSpec",
    "compute_dataset_stats",
    "dataset_clean_labels",
    "dataset_num_classes",
    "get_dataset_spec",
    "is_clean_training_noise_type",
    "list_dataset_names",
    "load_classification_dataset",
    "normalize_noise_type",
    "resolve_data_root",
]
