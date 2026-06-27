#!/usr/bin/env python3
"""Copy only the uqlab modules required by the four-region notebook (+ optional CLI tests)."""

from __future__ import annotations

import argparse
import ast
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM = ROOT.parent / "uqlab-streamlit"

NOTEBOOK_SEEDS = [
    "uqlab.data.class_regions",
    "uqlab.data.packs",
    "uqlab.data.setup",
    "uqlab.evaluation.reporting.four_region_reporting",
    "uqlab.runtime_paths",
    "uqlab.runner.phases.config_view",
    "uqlab.runner.train_eval",
    "uqlab.shared.config.classification",
    "uqlab.shared.utils.classification",
    "uqlab.runner.execute",
]

TEST_SEEDS = NOTEBOOK_SEEDS + [
    "uqlab.evaluation.four_region_validation",
    "uqlab_orchestrator.run_spec",
    "uqlab_orchestrator.config.validation_config",
]

# Dropped from the standalone repo unless --with-tests (orchestrator / validation sweeps).
ORCHESTRATOR_TEST_FILES = (
    "test_four_region_validation.py",
    "test_four_region_split.py",
    "test_runner_signals.py",
)


def path_for_module(src_root: Path, name: str) -> Path | None:
    if not name.startswith(("uqlab.", "uqlab_orchestrator.")):
        return None
    base = src_root / name.replace(".", "/")
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    init = base / "__init__.py"
    if init.is_file():
        return init
    return None


def _resolve_relative(current_pkg: str, level: int, module: str | None) -> str:
    parts = current_pkg.split(".")
    if level == 0:
        return module or ""
    up = level - 1
    base = parts[: len(parts) - up] if up else parts
    if module:
        return ".".join(base + module.split("."))
    return ".".join(base)


def parse_imports(path: Path, src_root: Path) -> set[str]:
    mods: set[str] = set()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except OSError:
        return mods

    try:
        rel = path.relative_to(src_root)
        if rel.name == "__init__.py":
            pkg_parts = rel.parts[:-1]
        else:
            pkg_parts = rel.with_suffix("").parts[:-1]
        current_pkg = ".".join(pkg_parts)
    except ValueError:
        current_pkg = ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(("uqlab", "uqlab_orchestrator")):
                    mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            level = node.level or 0
            if level:
                full = _resolve_relative(current_pkg, level, node.module)
            else:
                full = node.module or ""
            if not full.startswith(("uqlab", "uqlab_orchestrator")):
                continue
            for alias in node.names:
                if alias.name == "*":
                    mods.add(full)
                else:
                    mods.add(f"{full}.{alias.name}")
    return mods


def collect_modules(src_root: Path, seeds: list[str]) -> set[str]:
    seen: set[str] = set()
    queue = list(seeds)
    parsed_files: set[Path] = set()

    while queue:
        mod = queue.pop(0)
        if mod in seen:
            continue
        seen.add(mod)

        path = None
        for i in range(len(mod.split(".")), 0, -1):
            path = path_for_module(src_root, ".".join(mod.split(".")[:i]))
            if path:
                break
        if not path:
            continue

        cur = path
        chain: list[Path] = []
        while True:
            if cur.is_file():
                chain.append(cur)
            init = cur if cur.is_dir() else cur.parent
            init_file = init / "__init__.py"
            if init_file.exists():
                chain.append(init_file)
            if init.name in ("uqlab", "uqlab_orchestrator", "src"):
                break
            cur = init.parent

        for p in set(chain):
            if p in parsed_files:
                continue
            parsed_files.add(p)
            for imp in parse_imports(p, src_root):
                if not imp.startswith(("uqlab", "uqlab_orchestrator")):
                    continue
                candidate = imp
                while candidate not in seen:
                    queue.append(candidate)
                    if path_for_module(src_root, candidate):
                        break
                    parts = candidate.split(".")
                    if len(parts) <= 2:
                        break
                    candidate = ".".join(parts[:-1])

    return seen


def module_files(src_root: Path, modules: set[str]) -> set[Path]:
    files: set[Path] = set()
    for mod in modules:
        for i in range(2, len(mod.split(".")) + 1):
            p = path_for_module(src_root, ".".join(mod.split(".")[:i]))
            if p:
                files.add(p.resolve())

    # metrics.py shadows metrics/ package — keep directory when both match
    metrics_py = src_root / "uqlab/evaluation/metrics.py"
    metrics_dir = src_root / "uqlab/evaluation/metrics"
    if any(str(f).startswith(str(metrics_dir)) for f in files) and metrics_py in files:
        files.discard(metrics_py.resolve())

    return files


def collect_until_fixpoint(src_root: Path, seeds: list[str], *, max_rounds: int = 8) -> set[str]:
    modules = collect_modules(src_root, seeds)
    for _ in range(max_rounds):
        files = module_files(src_root, modules)
        expanded = set(modules)
        for path in files:
            for imp in parse_imports(path, src_root):
                if imp.startswith(("uqlab", "uqlab_orchestrator")):
                    expanded.add(imp)
                    parts = imp.split(".")
                    for i in range(2, len(parts) + 1):
                        expanded.add(".".join(parts[:i]))
        if expanded <= modules:
            break
        modules = expanded
    return modules


def copy_subset(
    upstream: Path,
    dest: Path,
    *,
    include_tests: bool,
) -> tuple[int, int]:
    src_root = upstream / "src"
    seeds = TEST_SEEDS if include_tests else NOTEBOOK_SEEDS
    modules = collect_until_fixpoint(src_root, seeds)
    files = module_files(src_root, modules)

    for pkg in ("uqlab", "uqlab_orchestrator"):
        target = dest / "src" / pkg
        if target.exists():
            shutil.rmtree(target)

    for src in sorted(files):
        rel = src.relative_to(src_root.resolve())
        dst = dest / "src" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    return len(modules), len(files)


def prune_orchestrator_tests(dest: Path) -> int:
    tests = dest / "tests"
    removed = 0
    for name in ORCHESTRATOR_TEST_FILES:
        path = tests / name
        if path.is_file():
            path.unlink()
            removed += 1
    orch = dest / "src" / "uqlab_orchestrator"
    if orch.is_dir():
        shutil.rmtree(orch)
    return removed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--dest", type=Path, default=ROOT)
    parser.add_argument(
        "--with-tests",
        action="store_true",
        help="Include four_region_validation, uqlab_orchestrator, and orchestrator tests",
    )
    parser.add_argument(
        "--notebook-only",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    upstream = args.upstream.resolve()
    if not (upstream / "src" / "uqlab").is_dir():
        print(f"Upstream not found: {upstream}", file=sys.stderr)
        return 1

    include_tests = args.with_tests and not args.notebook_only
    dest = args.dest.resolve()
    n_mod, n_files = copy_subset(upstream, dest, include_tests=include_tests)
    if not include_tests:
        n_pruned = prune_orchestrator_tests(dest)
    else:
        n_pruned = 0

    total = sum(1 for _ in (dest / "src").rglob("*") if _.is_file())
    mode = "notebook+tests" if include_tests else "notebook-only"
    print(
        f"Subset ({mode}): {n_mod} modules, {n_files} Python files, "
        f"{total} files under src/"
        + (f", removed {n_pruned} orchestrator test(s)" if n_pruned else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
