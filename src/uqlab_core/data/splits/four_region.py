"""
Four-region benchmark partition — read this file first.

Splits CIFAR-10 (or any 10-class set) into four **regions** by class id.
Each region feeds one **eval pack**: a held-out test subset scored separately
so AUROC can ask “does this signal rise for the uncertainty type we injected?”

| YAML region | What we simulate | Eval pack (``SplitSpec`` field) | ``per_sample_signals.csv`` ``group`` |
|-------------|------------------|----------------------------------|--------------------------------------|
| ``noisy`` | Aleatoric — flipped labels on train | ``aleatoric_eval_indices`` | ``aleatoric_like`` |
| ``sparse`` | Epistemic — few train samples per class | ``epistemic_eval_indices`` | ``epistemic_like`` |
| ``clean`` | Low-uncertainty baseline | ``clean_eval_indices`` | ``clean`` |
| ``ood`` | Classes withheld from training | ``ood_eval_indices`` | ``ood_like`` |

Built by :func:`build_four_region_split` (after :func:`apply_region_noise` on the
noisy region). Materialized into tensors in ``buildData.prepare_eval_tensors``.

Enable in experiment YAML::

    data:
      partition_mode: four_region
      class_regions:  # optional; defaults to DEFAULT_FOUR_REGION_PRESET
        noisy: {classes: [0,1,2,3], label_flip_pct: 30.0, train_fraction: 1.0}
        ...

Public entry for splits: :func:`build_split_spec` (called from ``setup.build_pilot_split_spec``).
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np

from uqlab_core.data.datasets.registry import dataset_clean_labels, dataset_num_classes
from uqlab_core.data.splits.experiment_loader import SplitSpec

logger = logging.getLogger(__name__)

REGION_NOISY = "noisy"
REGION_SPARSE = "sparse"
REGION_CLEAN = "clean"
REGION_OOD = "ood"

ALL_REGIONS = (REGION_NOISY, REGION_SPARSE, REGION_CLEAN, REGION_OOD)

# CIFAR-10 classes 0–9 in four blocks of two.
DEFAULT_FOUR_REGION_PRESET: dict[str, dict[str, Any]] = {
    REGION_NOISY: {"classes": [0, 1, 2, 3], "label_flip_pct": 30.0, "train_fraction": 1.0},
    REGION_SPARSE: {"classes": [4, 5], "train_fraction": 0.10},
    REGION_CLEAN: {"classes": [6, 7], "train_fraction": 1.0},
    REGION_OOD: {"classes": [8, 9], "train_fraction": 0.0},
}


def normalize_class_regions(raw: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Deep-copy and normalize region specs from workflow or YAML."""
    if not raw:
        return {k: dict(v) for k, v in DEFAULT_FOUR_REGION_PRESET.items()}
    out: dict[str, dict[str, Any]] = {}
    for name in ALL_REGIONS:
        spec = dict(raw.get(name) or DEFAULT_FOUR_REGION_PRESET[name])
        spec["classes"] = [int(c) for c in spec.get("classes") or []]
        if "train_fraction" in spec:
            spec["train_fraction"] = float(spec["train_fraction"])
        if "label_flip_pct" in spec:
            spec["label_flip_pct"] = float(spec["label_flip_pct"])
        out[name] = spec
    return out


def validate_class_regions(
    class_regions: Mapping[str, Mapping[str, Any]],
    *,
    num_classes: int = 10,
) -> None:
    """Every class 0..num_classes-1 appears in exactly one region."""
    seen: dict[int, str] = {}
    for region_name, spec in class_regions.items():
        if region_name not in ALL_REGIONS:
            raise ValueError(f"Unknown region {region_name!r}; expected one of {ALL_REGIONS}")
        for cls in spec.get("classes") or []:
            c = int(cls)
            if c < 0 or c >= num_classes:
                raise ValueError(f"Invalid class id {c} for region {region_name!r}")
            if c in seen:
                raise ValueError(f"Class {c} assigned to both {seen[c]!r} and {region_name!r}")
            seen[c] = region_name
    missing = [c for c in range(num_classes) if c not in seen]
    if missing:
        raise ValueError(f"Classes not assigned to any region: {missing}")


def inject_class_label_noise(
    dataset: object,
    classes: Sequence[int],
    flip_pct: float,
    *,
    seed: int = 42,
) -> None:
    """Flip ``flip_pct`` percent of labels within *classes* only (aleatoric region)."""
    if flip_pct <= 0 or not classes:
        return

    clean = np.asarray(dataset_clean_labels(dataset))
    num_classes = dataset_num_classes(dataset)
    class_set = {int(c) for c in classes}

    noisy = (
        np.asarray(dataset.noisy_labels).copy()
        if getattr(dataset, "noisy_labels", None) is not None
        else clean.copy()
    )
    mask = (
        np.asarray(dataset.noise_mask, dtype=bool).copy()
        if getattr(dataset, "noise_mask", None) is not None
        else np.zeros(len(clean), dtype=bool)
    )

    rng = np.random.default_rng(seed)
    for cls in class_set:
        cls_idx = np.where(clean == cls)[0]
        if len(cls_idx) == 0:
            continue
        n_flip = int(round(len(cls_idx) * float(flip_pct) / 100.0))
        if n_flip <= 0:
            continue
        flip_idx = rng.choice(cls_idx, size=min(n_flip, len(cls_idx)), replace=False)
        for idx in flip_idx:
            original = int(clean[idx])
            wrong = [c for c in range(num_classes) if c != original]
            noisy[idx] = int(rng.choice(wrong))
            mask[idx] = True

    dataset.noisy_labels = noisy
    dataset.noise_mask = mask
    dataset.noise_rate = float(mask.mean())


def apply_region_noise(
    dataset: object,
    class_regions: Mapping[str, Mapping[str, Any]],
    *,
    seed: int,
) -> None:
    """Apply per-region label flip (noisy block only)."""
    noisy_spec = class_regions.get(REGION_NOISY) or {}
    flip = float(noisy_spec.get("label_flip_pct") or 0.0)
    classes = noisy_spec.get("classes") or []
    inject_class_label_noise(dataset, classes, flip, seed=seed)


def _class_to_region(class_regions: Mapping[str, Mapping[str, Any]]) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for region_name, spec in class_regions.items():
        for cls in spec.get("classes") or []:
            mapping[int(cls)] = region_name
    return mapping


def build_four_region_split(
    dataset: object,
    class_regions: Mapping[str, Mapping[str, Any]],
    *,
    regular_train_per_class: int,
    eval_per_group: int,
    seed: int,
) -> SplitSpec:
    """
    Partition dataset indices into training data and four eval packs.

    **Eval packs** are disjoint held-out test pools. Downstream code loads each
    pool as tensors (``clean_eval_pack``, ``aleatoric_eval_pack``, …), tags every
    sample with a ``group`` label, and scores uncertainty signals per group (AUROC).

    Region → eval pack (call :func:`apply_region_noise` first so noisy labels exist):

    +----------------+--------------------------------------------------+---------------------------+
    | YAML region    | Samples in this eval pack                          | ``group`` in CSV          |
    +================+==================================================+===========================+
    | ``noisy``      | Held-out **noisy-region** indices with flipped label | ``aleatoric_like``      |
    | ``sparse``     | Held-out **sparse-region** indices (under-trained)   | ``epistemic_like``      |
    | ``clean``      | Held-out **clean-region** indices (classes 6--7; no label flip) | ``clean``               |
    | ``ood``        | All indices from **ood-region** classes (no train)   | ``ood_like``              |
    +----------------+--------------------------------------------------+---------------------------+

    Training uses the complement: per-class ``train_fraction`` caps how many
    indices enter ``train_indices``; everything else is eligible for an eval pool.

    Args:
        dataset: Classification dataset with ``clean_labels`` (and ``noise_mask``
            after :func:`apply_region_noise`).
        class_regions: Four blocks ``noisy`` / ``sparse`` / ``clean`` / ``ood``.
        regular_train_per_class: Cap on train samples per fully-supported class.
        eval_per_group: Max samples drawn from each eval pack (random subset).
        seed: RNG seed for shuffling and subsampling.

    Returns:
        :class:`~uqlab_core.data.splits.experiment_loader.SplitSpec` with
        ``*_eval_indices`` arrays ready for ``buildData`` materialization.
    """
    validate_class_regions(class_regions, num_classes=dataset_num_classes(dataset))
    regions = normalize_class_regions(class_regions)
    c2r = _class_to_region(regions)

    rng = np.random.default_rng(seed)
    clean_labels = dataset_clean_labels(dataset)
    raw_noise_mask = getattr(dataset, "noise_mask", None)
    noise_mask = (
        np.asarray(raw_noise_mask, dtype=bool)
        if raw_noise_mask is not None
        else np.zeros(len(clean_labels), dtype=bool)
    )
    num_classes = dataset_num_classes(dataset)

    train_parts: list[int] = []
    # Candidate pools before eval_per_group subsampling (one pool per eval pack).
    clean_pool: list[int] = []       # clean region held-out only
    aleatoric_pool: list[int] = []   # noisy region held-out with flipped label
    epistemic_pool: list[int] = []   # sparse region held-out (model saw few train examples)
    ood_pool: list[int] = []         # ood region — entire class goes to test (train_fraction=0)

    for cls in range(num_classes):
        region = c2r[cls]
        spec = regions[region]
        cls_all = np.where(clean_labels == cls)[0]
        rng.shuffle(cls_all)
        train_fraction = float(spec.get("train_fraction", 1.0))

        # OOD region: no training samples; all indices are test-only.
        if region == REGION_OOD or train_fraction <= 0.0:
            ood_pool.extend(cls_all.tolist())
            continue

        if train_fraction >= 1.0:
            n_train = min(len(cls_all), int(regular_train_per_class))
        else:
            n_train = max(0, int(round(len(cls_all) * train_fraction)))

        train_sel = cls_all[:n_train]
        held_out = cls_all[n_train:]  # not used for training → eval pack candidates
        train_parts.extend(train_sel.tolist())

        clean_mask = ~noise_mask
        if region == REGION_NOISY:
            # Aleatoric pack: only flipped-label held-out samples.
            aleatoric_pool.extend([int(i) for i in held_out if noise_mask[i]])
        elif region == REGION_SPARSE:
            epistemic_pool.extend([int(i) for i in held_out if clean_mask[i]])
        elif region == REGION_CLEAN:
            clean_pool.extend([int(i) for i in held_out if clean_mask[i]])

    train_indices = np.array(sorted(set(train_parts)), dtype=np.int64)

    def _sample_eval_pack(pool: list[int]) -> np.ndarray:
        """Draw up to ``eval_per_group`` indices from a candidate pool."""
        arr = np.array(pool, dtype=np.int64)
        if len(arr) == 0:
            return arr
        rng.shuffle(arr)
        return arr[: min(eval_per_group, len(arr))]

    sparse_classes = [int(c) for c in regions[REGION_SPARSE].get("classes") or []]

    return SplitSpec(
        train_indices=train_indices,
        clean_eval_indices=_sample_eval_pack(clean_pool),
        aleatoric_eval_indices=_sample_eval_pack(aleatoric_pool),
        epistemic_eval_indices=_sample_eval_pack(epistemic_pool),
        ood_eval_indices=_sample_eval_pack(ood_pool),
        under_supported_classes=sparse_classes,
    )


# Backward-compatible alias (prefer build_four_region_split).
sample_indices_for_four_region = build_four_region_split


def build_split_spec(request: Any, dataset: object, *, seed: int) -> SplitSpec:
    """
    Four-region entry: apply region noise, sample indices, log pool sizes.

    ``request`` must expose ``class_regions``, ``regular_train_per_class``, ``eval_per_group``.
    """
    if not request.class_regions:
        raise ValueError("class_regions required when partition_mode=four_region")
    validate_class_regions(request.class_regions, num_classes=request.num_classes)
    regions = normalize_class_regions(request.class_regions)
    apply_region_noise(dataset, regions, seed=seed)
    split_spec = build_four_region_split(
        dataset,
        regions,
        regular_train_per_class=request.regular_train_per_class,
        eval_per_group=request.eval_per_group,
        seed=seed,
    )
    logger.info(
        "Four-region splits: train=%s clean=%s aleatoric=%s epistemic=%s ood=%s",
        len(split_spec.train_indices),
        len(split_spec.clean_eval_indices),
        len(split_spec.aleatoric_eval_indices),
        len(split_spec.epistemic_eval_indices),
        len(split_spec.ood_eval_indices),
    )
    return split_spec


def _format_class_list(classes: Sequence[int]) -> str:
    """Compact class list for notebook labels (e.g. ``0–3`` or ``[2, 5, 7]``)."""
    if not classes:
        return "—"
    ordered = sorted(int(c) for c in classes)
    if len(ordered) > 1 and ordered == list(range(ordered[0], ordered[-1] + 1)):
        return f"{ordered[0]}–{ordered[-1]}"
    return str(ordered)


def describe_four_region_split(
    split_spec: SplitSpec,
    class_regions: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, int]:
    """
    Human-readable train/eval counts per eval pack (for notebooks).

    When ``class_regions`` is passed (e.g. notebook ``CLASS_REGIONS``), each line
    includes the class ids from config.
    """
    regions = normalize_class_regions(class_regions) if class_regions else None

    def _pack_label(
        region: str,
        group: str,
        note: str,
        count: int,
    ) -> str:
        if regions is None:
            return f"{note} → group `{group}`"
        spec = regions[region]
        cls = _format_class_list(spec.get("classes") or [])
        extra = ""
        if region == REGION_NOISY and spec.get("label_flip_pct"):
            extra = f", {spec['label_flip_pct']:.0f}% label flip"
        elif region == REGION_SPARSE:
            frac = float(spec.get("train_fraction", 1.0))
            extra = f", {frac * 100:.0f}% train fraction"
        elif region == REGION_CLEAN:
            extra = ", full train"
        elif region == REGION_OOD:
            extra = ", 0% train (withheld)"
        return f"{note} [{region}: labels {cls}{extra}] → `{group}`"

    train_note = "train (noisy + sparse + clean regions"
    if regions is not None:
        parts = []
        for name in (REGION_NOISY, REGION_SPARSE, REGION_CLEAN):
            spec = regions[name]
            if float(spec.get("train_fraction", 1.0)) > 0:
                parts.append(f"{name} {_format_class_list(spec.get('classes') or [])}")
        train_note = f"train ({' + '.join(parts)}; OOD labels {_format_class_list(regions[REGION_OOD].get('classes') or [])} excluded)"

    return {
        train_note: len(split_spec.train_indices),
        _pack_label(REGION_CLEAN, "clean", "clean eval pack", len(split_spec.clean_eval_indices)): len(
            split_spec.clean_eval_indices
        ),
        _pack_label(
            REGION_NOISY,
            "aleatoric_like",
            "aleatoric eval pack",
            len(split_spec.aleatoric_eval_indices),
        ): len(split_spec.aleatoric_eval_indices),
        _pack_label(
            REGION_SPARSE,
            "epistemic_like",
            "epistemic eval pack",
            len(split_spec.epistemic_eval_indices),
        ): len(split_spec.epistemic_eval_indices),
        _pack_label(
            REGION_OOD,
            "ood_like",
            "ood eval pack",
            len(split_spec.ood_eval_indices),
        ): len(split_spec.ood_eval_indices),
    }
