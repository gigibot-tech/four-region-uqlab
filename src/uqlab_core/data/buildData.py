"""
Data pipeline — config to train/eval tensor packs.

Public API (2-hop mental model)
-------------------------------
1. :func:`plan_run_data` — YAML → dataset + splits + input mode
2. :func:`materialize_run_data` — plan → torch packs
3. :func:`build_run_data` — both steps (start here)

See also: :mod:`uqlab_core.data.datasets.run_input` (image branch impl).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import torch

from uqlab_core.data.datasets.registry import (
    get_dataset_spec,
    load_classification_dataset,
)
from uqlab_core.data.datasets.run_input import (
    CIFAR10NImageDataset,
    ClassificationImageDataset,
    build_image_run_packs,
    get_dataset_image_transform,
    load_image_datasets,
)
from uqlab_core.data.splits.experiment_loader import (
    SplitSpec,
    expects_aleatoric_eval,
    expects_epistemic_eval,
    sample_indices_for_experiment,
)
from uqlab_core.data.splits.four_region import normalize_class_regions
from uqlab_core.models.features.feature_extractors import (
    assert_dinov2_weights_for_config,
    build_embedding_run_packs,
)
from uqlab_core.models.scope.architecture import normalize_architecture
from uqlab_core.run_artifacts import GROUP_ALEATORIC, GROUP_CLEAN, GROUP_EPISTEMIC, GROUP_OOD
from uqlab_core.shared.config.classification import ExperimentConfig, TrainingConfig
from uqlab_core.shared.utils.classification import auto_device, dino_transform

logger = logging.getLogger(__name__)

RunDataMode = Literal["embeddings", "images"]

EVAL_PACK_KEYS = frozenset(
    {"features", "noisy_labels", "clean_labels", "is_noisy", "original_indices"}
)


# --- Types ---


@dataclass(frozen=True)
class PilotDataRequest:
    """Normalized data-phase inputs extracted from ``ExperimentConfig``."""

    dataset_name: str
    num_classes: int
    data_root: Path
    noise_type: str
    effective_noise_type: str
    aleatoric_noise_percentage: Optional[float]
    alea_for_load: Optional[float]
    under_supported_classes: list[int]
    under_train_per_class: int
    regular_train_per_class: int
    eval_per_group: int
    partition_mode: str = "legacy"
    class_regions: Optional[dict] = None
    per_class_config: Optional[dict] = None


@dataclass(frozen=True)
class RunDataPlan:
    """Carrier: dataset + splits + how the model consumes inputs."""

    dataset: object
    split_spec: SplitSpec
    input_mode: RunDataMode
    parsed: PilotDataRequest

    @property
    def dataset_name(self) -> str:
        return self.parsed.dataset_name

    @property
    def num_classes(self) -> int:
        return self.parsed.num_classes

    @property
    def data_root(self) -> Path:
        return self.parsed.data_root

    @property
    def noise_type(self) -> str:
        return self.parsed.noise_type


@dataclass
class ExperimentDataContext:
    """Compat context for runner / thesis tooling."""

    dataset: object
    split_spec: SplitSpec
    dataset_name: str
    num_classes: int
    data_root: Path
    noise_type: str
    effective_noise_type: str
    aleatoric_noise_percentage: Optional[float]
    alea_for_load: Optional[float]
    under_supported_classes: list[int]
    request: PilotDataRequest | None = None

    @classmethod
    def from_request(
        cls,
        request: PilotDataRequest,
        *,
        dataset: object,
        split_spec: SplitSpec,
    ) -> ExperimentDataContext:
        return cls(
            dataset=dataset,
            split_spec=split_spec,
            dataset_name=request.dataset_name,
            num_classes=request.num_classes,
            data_root=request.data_root,
            noise_type=request.noise_type,
            effective_noise_type=request.effective_noise_type,
            aleatoric_noise_percentage=request.aleatoric_noise_percentage,
            alea_for_load=request.alea_for_load,
            under_supported_classes=list(request.under_supported_classes),
            request=request,
        )

    @classmethod
    def from_plan(cls, plan: RunDataPlan) -> ExperimentDataContext:
        return cls.from_request(
            plan.parsed, dataset=plan.dataset, split_spec=plan.split_spec
        )


@dataclass(frozen=True)
class RunDataPacks:
    """Train subset + four eval pools + concatenated eval tensors."""

    train_dataset: Any
    clean_eval_pack: dict[str, torch.Tensor]
    aleatoric_eval_pack: dict[str, torch.Tensor]
    epistemic_eval_pack: dict[str, torch.Tensor]
    ood_eval_pack: dict[str, torch.Tensor]
    eval_data: dict[str, torch.Tensor]
    eval_inputs: torch.Tensor
    mode: RunDataMode
    feature_dim: int | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "train_dataset": self.train_dataset,
            "clean_eval_pack": self.clean_eval_pack,
            "aleatoric_eval_pack": self.aleatoric_eval_pack,
            "epistemic_eval_pack": self.epistemic_eval_pack,
            "ood_eval_pack": self.ood_eval_pack,
            "eval_data": self.eval_data,
            "eval_inputs": self.eval_inputs,
            "mode": self.mode,
            "feature_dim": self.feature_dim,
        }


@dataclass
class RunDataBundle:
    """Output of :func:`build_run_data` — ready for :func:`run_paper_experiment`."""

    dataset: object
    split_spec: SplitSpec
    data_pack: dict[str, Any]
    request: PilotDataRequest
    ctx: ExperimentDataContext
    plan: RunDataPlan | None = None

    @property
    def train_dataset(self) -> Any:
        return self.data_pack["train_dataset"]

    @property
    def mode(self) -> str:
        return self.data_pack["mode"]

    @property
    def feature_dim(self) -> int | None:
        return self.data_pack.get("feature_dim")

    @classmethod
    def from_plan(cls, plan: RunDataPlan, packs: RunDataPacks) -> RunDataBundle:
        ctx = ExperimentDataContext.from_plan(plan)
        return cls(
            dataset=plan.dataset,
            split_spec=plan.split_spec,
            data_pack=packs.as_dict(),
            request=plan.parsed,
            ctx=ctx,
            plan=plan,
        )


# --- Pipeline: plan ---


def plan_run_data(
    config: ExperimentConfig,
    project_root: Path,
    *,
    seed: int,
) -> RunDataPlan:
    """Config → loaded dataset, index splits, and input mode (embeddings vs images)."""
    parsed = _parse_config(config, project_root)
    _validate_config(parsed)
    dataset = _load_dataset(parsed)
    split_spec = _build_split(parsed, dataset, seed=seed)
    _validate_split(parsed, split_spec)
    mode = _input_mode(config)
    logger.info("Run data plan: dataset=%s mode=%s", parsed.dataset_name, mode)
    return RunDataPlan(
        dataset=dataset,
        split_spec=split_spec,
        input_mode=mode,
        parsed=parsed,
    )


# --- Pipeline: materialize ---


def materialize_run_data(
    plan: RunDataPlan,
    config: ExperimentConfig,
    *,
    device: torch.device,
    feature_cache_dir: Path,
    feature_batch_size: int,
) -> RunDataPacks:
    """Plan → train/eval torch packs (DINO embeddings or image tensors)."""
    assert_dinov2_weights_for_config(config, device)
    feature_dim: int | None = None

    if plan.input_mode == "embeddings":
        if config.model is None:
            raise ValueError("ExperimentConfig.model must be set for embeddings mode")
        train_dataset, clean, alea, epis, ood, feature_dim = build_embedding_run_packs(
            config=config.model,
            device=device,
            dataset=plan.dataset,
            split_spec=plan.split_spec,
            feature_cache_dir=feature_cache_dir,
            noise_type=plan.noise_type,
            feature_batch_size=feature_batch_size,
        )
    elif plan.input_mode == "images":
        train_dataset, clean, alea, epis, ood = build_image_run_packs(
            plan.dataset,
            plan.split_spec,
            dataset_name=plan.dataset_name,
        )
    else:
        raise ValueError(f"Unsupported input mode: {plan.input_mode}")

    eval_data = _concat_eval_packs(clean, alea, epis, ood)
    return RunDataPacks(
        train_dataset=train_dataset,
        clean_eval_pack=clean,
        aleatoric_eval_pack=alea,
        epistemic_eval_pack=epis,
        ood_eval_pack=ood,
        eval_data=eval_data,
        eval_inputs=eval_data["eval_inputs"],
        mode=plan.input_mode,
        feature_dim=feature_dim,
    )


def build_run_data(
    config: ExperimentConfig,
    project_root: Path,
    *,
    seed: int,
    device: torch.device | None = None,
    feature_cache_dir: Path | None = None,
    feature_batch_size: int | None = None,
) -> RunDataBundle:
    """
    **Start here.** YAML config → dataset, splits, and train/eval tensor packs.

    Two internal hops: :func:`plan_run_data` then :func:`materialize_run_data`.
    """
    plan = plan_run_data(config, project_root, seed=seed)
    dev = device or auto_device()
    cache = feature_cache_dir or (project_root / config.paths.feature_cache_dir)
    batch = (
        feature_batch_size
        if feature_batch_size is not None
        else TrainingConfig().feature_batch_size
    )
    packs = materialize_run_data(
        plan,
        config,
        device=dev,
        feature_cache_dir=cache,
        feature_batch_size=batch,
    )
    return RunDataBundle.from_plan(plan, packs)


# --- Compat aliases ---


def parse_pilot_data_request(
    config: ExperimentConfig,
    project_root: Path,
) -> PilotDataRequest:
    return _parse_config(config, project_root)


def validate_pilot_data_request(request: PilotDataRequest) -> None:
    _validate_config(request)


def load_pilot_dataset(request: PilotDataRequest, *, seed: int = 42) -> object:
    del seed
    return _load_dataset(request)


def build_pilot_split_spec(
    request: PilotDataRequest, dataset: object, *, seed: int
) -> SplitSpec:
    return _build_split(request, dataset, seed=seed)


def validate_pilot_split_spec(request: PilotDataRequest, split_spec: SplitSpec) -> None:
    _validate_split(request, split_spec)


def step1_load_dataset_and_splits(
    config: ExperimentConfig,
    project_root: Path,
    *,
    seed: int,
) -> ExperimentDataContext:
    return ExperimentDataContext.from_plan(plan_run_data(config, project_root, seed=seed))


prepare_experiment_data = step1_load_dataset_and_splits


def get_data_loading_mode(config: ExperimentConfig) -> RunDataMode:
    return _base_input_mode(config)


def resolve_run_data_mode(config: ExperimentConfig) -> RunDataMode:
    return _input_mode(config)


detect_run_input_mode = resolve_run_data_mode


def prepare_eval_tensors(
    clean_eval_pack: dict,
    aleatoric_eval_pack: dict,
    epistemic_eval_pack: dict,
    ood_eval_pack: dict | None = None,
) -> dict[str, torch.Tensor]:
    return _concat_eval_packs(
        clean_eval_pack,
        aleatoric_eval_pack,
        epistemic_eval_pack,
        ood_eval_pack or {},
    )


prepare_eval_data = prepare_eval_tensors


def prepare_run_data_context(
    *,
    config: ExperimentConfig,
    dataset,
    split_spec: SplitSpec,
    dataset_name: str,
    device: torch.device,
    feature_cache_dir: Path,
    noise_type: str,
    feature_batch_size: int,
    ds_spec=None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    del ds_spec
    root = project_root or feature_cache_dir.parent
    parsed = parse_pilot_data_request(config, root)
    plan = RunDataPlan(
        dataset=dataset,
        split_spec=split_spec,
        input_mode=_input_mode(config),
        parsed=parsed,
    )
    packs = materialize_run_data(
        plan,
        config,
        device=device,
        feature_cache_dir=feature_cache_dir,
        feature_batch_size=feature_batch_size,
    )
    return packs.as_dict()


def step2_materialize_tensor_packs(
    config: ExperimentConfig,
    ctx: ExperimentDataContext,
    *,
    device: torch.device,
    feature_cache_dir: Path,
    feature_batch_size: int,
    project_root: Path | None = None,
) -> dict[str, Any]:
    root = project_root or feature_cache_dir.parent
    parsed = ctx.request or parse_pilot_data_request(config, root)
    plan = RunDataPlan(
        dataset=ctx.dataset,
        split_spec=ctx.split_spec,
        input_mode=_input_mode(config),
        parsed=parsed,
    )
    packs = materialize_run_data(
        plan,
        config,
        device=device,
        feature_cache_dir=feature_cache_dir,
        feature_batch_size=feature_batch_size,
    )
    return packs.as_dict()


# --- Private: plan helpers ---


def _resolve_data_root(config: ExperimentConfig, project_root: Path) -> Path:
    root = Path(getattr(config.paths, "data_root", None) or config.paths.cifar10n_root)
    return root if root.is_absolute() else project_root / root


def _noise_pct_for_dataset_load(
    *,
    dataset_name: str,
    noise_type: str,
    aleatoric_noise_percentage: Optional[float],
) -> Optional[float]:
    if aleatoric_noise_percentage is not None and aleatoric_noise_percentage > 0:
        return float(aleatoric_noise_percentage)
    if dataset_name == "cifar10n" and noise_type not in (
        "clean_label",
        "none",
        "clean",
        "no_noise",
    ):
        return None
    return 0.0


def _parse_config(config: ExperimentConfig, project_root: Path) -> PilotDataRequest:
    if config.data is None or config.paths is None:
        raise ValueError("ExperimentConfig.data and .paths are required")

    data = config.data
    dataset_name = getattr(data, "dataset_name", None) or "cifar10"
    ds_spec = get_dataset_spec(dataset_name)
    noise_type = data.noise_type
    aleatoric_noise_percentage = data.aleatoric_noise_percentage
    under_supported_classes = list(data.under_supported_classes or [])
    partition_mode = str(getattr(data, "partition_mode", "legacy") or "legacy")
    class_regions = getattr(data, "class_regions", None)
    per_class_config = getattr(data, "per_class_config", None)
    if per_class_config is not None:
        partition_mode = "per_class"
    if partition_mode == "four_region":
        class_regions = normalize_class_regions(class_regions)
        sparse = class_regions.get("sparse", {}).get("classes") or []
        if sparse:
            under_supported_classes = [int(c) for c in sparse]

    effective_noise_type = noise_type
    if partition_mode == "four_region":
        effective_noise_type = "clean_label"
        aleatoric_noise_percentage = 0.0
    elif aleatoric_noise_percentage == 0:
        effective_noise_type = "clean_label"

    alea_for_load = _noise_pct_for_dataset_load(
        dataset_name=dataset_name,
        noise_type=noise_type,
        aleatoric_noise_percentage=aleatoric_noise_percentage,
    )
    if partition_mode == "four_region":
        alea_for_load = 0.0

    return PilotDataRequest(
        dataset_name=dataset_name,
        num_classes=ds_spec.num_classes,
        data_root=_resolve_data_root(config, project_root),
        noise_type=noise_type,
        effective_noise_type=effective_noise_type,
        aleatoric_noise_percentage=aleatoric_noise_percentage,
        alea_for_load=alea_for_load,
        under_supported_classes=under_supported_classes,
        under_train_per_class=int(data.under_train_per_class),
        regular_train_per_class=int(data.regular_train_per_class)
        if data.regular_train_per_class is not None
        else int(data.under_train_per_class),
        eval_per_group=int(data.eval_per_group),
        partition_mode=partition_mode,
        class_regions=class_regions,
        per_class_config=per_class_config,
    )


def _validate_config(request: PilotDataRequest) -> None:
    if request.regular_train_per_class < 0:
        raise ValueError(f"Invalid regular_train_per_class={request.regular_train_per_class}")
    if request.under_train_per_class < 0:
        raise ValueError(f"Invalid under_train_per_class={request.under_train_per_class}")
    if request.eval_per_group <= 0:
        raise ValueError(f"Invalid eval_per_group={request.eval_per_group}")

    if request.partition_mode == "per_class":
        raise NotImplementedError(
            "partition_mode=per_class is configured but not yet implemented in the "
            "data pipeline; use legacy or four_region"
        )

    if request.partition_mode == "four_region":
        if not request.class_regions:
            raise ValueError("class_regions required when partition_mode=four_region")
        from uqlab_core.data.splits.four_region import validate_class_regions

        validate_class_regions(request.class_regions, num_classes=request.num_classes)
        return

    if not request.under_supported_classes:
        raise ValueError("under_supported_classes must specify at least one class")

    for cls in request.under_supported_classes:
        if cls < 0 or cls >= request.num_classes:
            raise ValueError(
                f"Invalid class {cls} in under_supported_classes "
                f"(valid: 0..{request.num_classes - 1})"
            )


def _load_dataset(request: PilotDataRequest) -> object:
    logger.info(
        "Loading %s via dataset factory (root=%s, alea_for_load=%s)",
        request.dataset_name,
        request.data_root,
        request.alea_for_load,
    )
    dataset = load_classification_dataset(
        request.dataset_name,
        root=request.data_root,
        noise_type=request.noise_type,
        aleatoric_noise_percentage=request.alea_for_load,
        train=True,
        download=True,
        transform=dino_transform(),
    )
    if getattr(dataset, "noise_mask", None) is not None:
        logger.info(
            "Loaded %s samples, noise rate %.2f%%",
            len(dataset),
            float(getattr(dataset, "noise_rate", 0)) * 100,
        )
    else:
        logger.info("Loaded %s samples", len(dataset))
    return dataset


def _build_split(request: PilotDataRequest, dataset: object, *, seed: int) -> SplitSpec:
    if request.partition_mode == "per_class":
        raise NotImplementedError(
            "partition_mode=per_class is configured but not yet implemented in the "
            "data pipeline; use legacy or four_region"
        )

    if request.partition_mode == "four_region":
        from uqlab_core.data.splits.four_region import build_split_spec

        return build_split_spec(request, dataset, seed=seed)

    split_spec = sample_indices_for_experiment(
        dataset,
        under_supported_classes=request.under_supported_classes,
        under_train_per_class=request.under_train_per_class,
        regular_train_per_class=request.regular_train_per_class,
        eval_per_group=request.eval_per_group,
        seed=seed,
        aleatoric_noise_percentage=request.aleatoric_noise_percentage or 0.0,
    )
    logger.info(
        "Splits: train=%s clean=%s aleatoric=%s epistemic=%s ood=%s",
        len(split_spec.train_indices),
        len(split_spec.clean_eval_indices),
        len(split_spec.aleatoric_eval_indices),
        len(split_spec.epistemic_eval_indices),
        len(split_spec.ood_eval_indices),
    )
    return split_spec


def _validate_split(request: PilotDataRequest, split_spec: SplitSpec) -> None:
    all_empty = (
        len(split_spec.clean_eval_indices) == 0
        and len(split_spec.aleatoric_eval_indices) == 0
        and len(split_spec.epistemic_eval_indices) == 0
        and len(split_spec.ood_eval_indices) == 0
    )
    if all_empty:
        raise RuntimeError("All evaluation groups are empty — check training/eval budget.")

    if len(split_spec.aleatoric_eval_indices) == 0 and expects_aleatoric_eval(
        request.aleatoric_noise_percentage
    ):
        raise RuntimeError(
            f"Aleatoric benchmark requested ({request.aleatoric_noise_percentage}% noise) "
            "but aleatoric eval pool is empty."
        )

    if len(split_spec.epistemic_eval_indices) == 0 and expects_epistemic_eval(
        request.under_supported_classes,
        under_train_per_class=request.under_train_per_class,
        regular_train_per_class=request.regular_train_per_class,
    ):
        logger.warning("Epistemic eval pool is empty — epistemic AUROC will be NaN.")


def _base_input_mode(config: ExperimentConfig) -> RunDataMode:
    model_config = config.model
    if model_config is None:
        raise ValueError("ExperimentConfig.model must be set")
    if model_config.training_mode == "feature_space":
        return "embeddings"
    if model_config.training_mode == "end_to_end":
        return "images"
    raise ValueError(f"Unknown training mode: {model_config.training_mode}")


def _input_mode(config: ExperimentConfig) -> RunDataMode:
    mode = _base_input_mode(config)
    if normalize_architecture(config.model.architecture) == "resnet18" and mode == "embeddings":
        logger.info(
            "ResNet with feature_space mode: Using images with frozen backbone "
            "(ResNet doesn't support feature caching like DINOv2)"
        )
        return "images"
    return mode


def _concat_eval_packs(
    clean_eval_pack: dict,
    aleatoric_eval_pack: dict,
    epistemic_eval_pack: dict,
    ood_eval_pack: dict | None = None,
) -> dict[str, torch.Tensor]:
    packs: list[tuple[dict, int]] = [
        (clean_eval_pack, GROUP_CLEAN),
        (aleatoric_eval_pack, GROUP_ALEATORIC),
        (epistemic_eval_pack, GROUP_EPISTEMIC),
    ]
    if ood_eval_pack is not None and len(ood_eval_pack.get("features", [])) > 0:
        packs.append((ood_eval_pack, GROUP_OOD))

    eval_inputs = torch.cat([p["features"] for p, _ in packs], dim=0)
    eval_group_labels = torch.cat(
        [torch.full((len(p["features"]),), code, dtype=torch.long) for p, code in packs],
        dim=0,
    )
    eval_clean_labels = torch.cat([p["clean_labels"] for p, _ in packs], dim=0)
    eval_is_noisy = torch.cat([p["is_noisy"] for p, _ in packs], dim=0)
    eval_noisy_labels = torch.cat([p["noisy_labels"] for p, _ in packs], dim=0)
    eval_dataset_index = torch.cat([p["original_indices"] for p, _ in packs], dim=0)
    return {
        "eval_inputs": eval_inputs,
        "eval_group_labels": eval_group_labels,
        "eval_clean_labels": eval_clean_labels,
        "eval_is_noisy": eval_is_noisy,
        "eval_noisy_labels": eval_noisy_labels,
        "eval_dataset_index": eval_dataset_index,
    }


__all__ = [
    "CIFAR10NImageDataset",
    "ClassificationImageDataset",
    "EVAL_PACK_KEYS",
    "ExperimentDataContext",
    "PilotDataRequest",
    "RunDataBundle",
    "RunDataMode",
    "RunDataPacks",
    "RunDataPlan",
    "build_run_data",
    "detect_run_input_mode",
    "get_data_loading_mode",
    "get_dataset_image_transform",
    "load_image_datasets",
    "materialize_run_data",
    "plan_run_data",
    "prepare_eval_data",
    "prepare_eval_tensors",
    "prepare_experiment_data",
    "prepare_run_data_context",
    "resolve_run_data_mode",
    "step1_load_dataset_and_splits",
    "step2_materialize_tensor_packs",
    # compat: parse/validate/load/build split
    "parse_pilot_data_request",
    "validate_pilot_data_request",
    "load_pilot_dataset",
    "build_pilot_split_spec",
    "validate_pilot_split_spec",
]
