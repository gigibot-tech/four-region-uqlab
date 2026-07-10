"""Add local or sibling ``src/`` to ``sys.path`` so ``import uqlab_core`` works from notebooks."""

from __future__ import annotations

import sys
from pathlib import Path


def candidate_repo_roots() -> list[Path]:
    seen: set[Path] = set()
    roots: list[Path] = []
    for base in (Path.cwd(), *Path.cwd().parents):
        for candidate in (
            base,
            base / "four-region-benchmark",
            base / "uqlab-streamlit",
        ):
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            roots.append(resolved)
    return roots


def ensure_uqlab_path() -> Path:
    """Return repo root whose ``src/`` contains ``uqlab_core`` (local vendor first)."""
    for base in candidate_repo_roots():
        # Prefer vendored copy in four-region-benchmark (or any repo with src/uqlab_core).
        local_src = base / "src"
        if (local_src / "uqlab_core").is_dir():
            src_s = str(local_src)
            if src_s not in sys.path:
                sys.path.insert(0, src_s)
            return base
        # Fallback: sibling uqlab-streamlit checkout.
        sibling_src = base / "uqlab-streamlit" / "src"
        if (sibling_src / "uqlab_core").is_dir():
            src_s = str(sibling_src)
            if src_s not in sys.path:
                sys.path.insert(0, src_s)
            return base / "uqlab-streamlit"
    raise ModuleNotFoundError(
        "Could not find src/uqlab_core. Either:\n"
        "  ./scripts/sync_uqlab_core.sh\n"
        "  pip install -e ../uqlab-streamlit/src/uqlab_core\n"
        "or open this repo next to uqlab-streamlit."
    )


def find_bootstrap_file() -> Path:
    here = Path(__file__).resolve()
    for candidate in (
        here,
        here.parent / "bootstrap_uqlab.py",
        *(base / "notebooks" / "bootstrap_uqlab.py" for base in candidate_repo_roots()),
    ):
        if candidate.is_file():
            return candidate
    raise ModuleNotFoundError("bootstrap_uqlab.py not found")


def load_bootstrap_module():
    import importlib.util

    path = find_bootstrap_file()
    spec = importlib.util.spec_from_file_location("bootstrap_uqlab", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load bootstrap from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
