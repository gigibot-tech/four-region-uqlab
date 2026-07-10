#!/usr/bin/env python3
"""Normalize notebook JSON for nbformat 5.x (stream name, cell ids, markdown cleanup)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.validator import normalize as normalize_nb


def normalize_notebook(nb: nbformat.NotebookNode, *, clear_outputs: bool = False) -> int:
    """Return count of fixes applied."""
    fixes = 0
    normalize_nb(nb)
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            if hasattr(cell, "outputs") and cell.outputs:
                cell.outputs = []
                fixes += 1
            if hasattr(cell, "execution_count") and cell.execution_count is not None:
                cell.execution_count = None
                fixes += 1
            continue
        if cell.cell_type != "code":
            continue
        if clear_outputs and cell.outputs:
            cell.outputs = []
            cell.execution_count = None
            fixes += 1
            continue
        for output in cell.outputs:
            if output.output_type == "stream" and not getattr(output, "name", None):
                output.name = "stdout"
                fixes += 1
    return fixes


def process_path(path: Path, *, write: bool, clear_outputs: bool = False) -> tuple[bool, int]:
    nb = nbformat.read(path, as_version=nbformat.NO_CONVERT)
    fixes = normalize_notebook(nb, clear_outputs=clear_outputs)
    nbformat.validate(nb)
    if write:
        nbformat.write(nb, path)
    return True, fixes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Notebook paths (default: notebooks/*.ipynb)",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write normalized notebooks back to disk",
    )
    parser.add_argument(
        "--clear-outputs",
        action="store_true",
        help="Strip all code-cell outputs (fixes stale invalid stream blobs)",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    paths = args.paths or sorted((root / "notebooks").glob("*.ipynb"))
    errors = 0
    for path in paths:
        path = path.resolve()
        try:
            ok, fixes = process_path(path, write=args.write, clear_outputs=args.clear_outputs)
            tag = "fixed" if args.write and fixes else "ok"
            print(f"{tag:5s} {path.name} ({fixes} fixes)" if ok else f"fail  {path.name}")
        except Exception as exc:
            print(f"FAIL  {path.name}: {exc}", file=sys.stderr)
            errors += 1
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
