#!/usr/bin/env python3
"""Upload the four-region results to private Hugging Face repos, and verify them.

Two repos, both private, same relative paths as the project:

- Dataset ``FOUR_REGION_HUB_DATA`` (default ``gigibot/four-region-benchmark-results``):
  everything under ``results/``, ``script-version/results/`` and ``artifacts/``, except checkpoints.
- Model ``FOUR_REGION_HUB_MODEL`` (default ``gigibot/four-region-benchmark-checkpoints``):
  every ``checkpoint.pt`` under ``results/``.

Usage (from the repo root):

    python scripts/upload_hub.py --upload    # create the repos if needed, then upload
    python scripts/upload_hub.py --verify    # compare remote paths and sizes with local files

Log in first with ``hf auth login`` (the account needs write access to the repos).
Public benchmark data (Fashion-MNIST, CIFAR-10) is not uploaded; the loaders download it.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, RepoFile

ROOT = Path(__file__).resolve().parents[1]
DATA_REPO = os.environ.get("FOUR_REGION_HUB_DATA", "gigibot/four-region-benchmark-results")
MODEL_REPO = os.environ.get("FOUR_REGION_HUB_MODEL", "gigibot/four-region-benchmark-checkpoints")

IGNORE = [".DS_Store", "**/.DS_Store", "**/__pycache__/**", "**/.pytest_cache/**"]
DATA_DIRS = ["results", "script-version/results", "artifacts"]
CARD_DATA = ROOT / "hub_cards" / "dataset_README.md"
CARD_MODEL = ROOT / "hub_cards" / "model_README.md"

api = HfApi()


def data_files() -> dict[str, int]:
    """Local files that belong in the dataset repo, keyed by repo path."""
    out: dict[str, int] = {}
    for d in DATA_DIRS:
        for f in (ROOT / d).rglob("*"):
            if not f.is_file() or f.name == ".DS_Store" or "__pycache__" in f.parts:
                continue
            if f.name == "checkpoint.pt":
                continue
            out[str(f.relative_to(ROOT))] = f.stat().st_size
    return out


def model_files() -> dict[str, int]:
    """Local checkpoints, keyed by repo path (same path as in the project)."""
    return {
        str(f.relative_to(ROOT)): f.stat().st_size
        for f in (ROOT / "results").rglob("checkpoint.pt")
    }


def upload() -> None:
    api.create_repo(DATA_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.create_repo(MODEL_REPO, repo_type="model", private=True, exist_ok=True)

    api.upload_file(path_or_fileobj=str(CARD_DATA), path_in_repo="README.md",
                    repo_id=DATA_REPO, repo_type="dataset", commit_message="Dataset card")
    api.upload_file(path_or_fileobj=str(CARD_MODEL), path_in_repo="README.md",
                    repo_id=MODEL_REPO, repo_type="model", commit_message="Model card")

    for d in DATA_DIRS:
        print(f"-> {DATA_REPO}: {d}/", flush=True)
        api.upload_folder(
            folder_path=str(ROOT / d), path_in_repo=d, repo_id=DATA_REPO, repo_type="dataset",
            ignore_patterns=IGNORE + ["**/checkpoint.pt"], commit_message=f"Upload {d}",
        )

    print(f"-> {MODEL_REPO}: checkpoints", flush=True)
    api.upload_folder(
        folder_path=str(ROOT / "results"), path_in_repo="results", repo_id=MODEL_REPO,
        repo_type="model", allow_patterns=["**/checkpoint.pt"], ignore_patterns=IGNORE,
        commit_message="Upload checkpoints",
    )
    print("upload finished")


def remote(repo: str, kind: str) -> dict[str, int]:
    tree = api.list_repo_tree(repo, repo_type=kind, recursive=True)
    return {i.path: (i.size or 0) for i in tree if isinstance(i, RepoFile)}


def compare(name: str, local: dict[str, int], rem: dict[str, int]) -> bool:
    # The card (README.md) lives at the repo root and is not a local project file.
    rem = {k: v for k, v in rem.items() if k not in ("README.md", ".gitattributes")}
    missing = sorted(set(local) - set(rem))
    extra = sorted(set(rem) - set(local))
    bad = sorted(k for k in set(local) & set(rem) if local[k] != rem[k])
    print(f"{name}: local={len(local)} remote={len(rem)} missing={len(missing)} "
          f"extra={len(extra)} size_mismatch={len(bad)}")
    for k in (missing + extra + bad)[:10]:
        print("   ", k, local.get(k), rem.get(k))
    return not (missing or extra or bad)


def verify() -> int:
    ok1 = compare("dataset", data_files(), remote(DATA_REPO, "dataset"))
    ok2 = compare("models", model_files(), remote(MODEL_REPO, "model"))
    print("ALL MATCH" if ok1 and ok2 else "MISMATCH")
    return 0 if ok1 and ok2 else 1


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--upload", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.upload:
        upload()
    sys.exit(verify() if args.verify else 0)


if __name__ == "__main__":
    main()
