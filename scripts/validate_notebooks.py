#!/usr/bin/env python3
"""Validate notebook JSON with nbformat (nbformat >= 5 stream outputs need name)."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat

from normalize_notebooks import normalize_notebook


def validate_notebooks(root: Path, *, fix: bool = False) -> int:
    errors = 0
    for path in sorted(root.glob("*.ipynb")):
        try:
            nb = nbformat.read(path, as_version=nbformat.NO_CONVERT)
            try:
                nbformat.validate(nb)
                print(f"OK  {path.name}")
            except Exception:
                if not fix:
                    raise
                fixes = normalize_notebook(nb)
                nbformat.validate(nb)
                nbformat.write(nb, path)
                print(f"FIX {path.name} ({fixes} repairs)")
        except Exception as exc:
            print(f"FAIL {path.name}: {exc}", file=sys.stderr)
            errors += 1
    return errors


def main() -> None:
    fix = "--fix" in sys.argv
    notebooks_dir = Path(__file__).resolve().parent.parent / "notebooks"
    failed = validate_notebooks(notebooks_dir, fix=fix)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
