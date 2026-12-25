# uqlab_core — Agent Instructions

<!-- Primary agent focus for notebook and assignment work. Repo pointer: ../../AGENTS.md → uqlab-streamlit/AGENTS.md -->

## Overview

Minimal uncertainty-quantification pipeline for notebooks and assignments. Five public entry points: `setup_notebook`, `build_run_data`, `run_paper_experiment`, `run_uncertainty_eval`, `run_four_region_benchmark` (via `uqlab_core.__init__` lazy exports).

Notebooks import **`uqlab_core` only** — never `uqlab`. Full lab (Streamlit, campaigns, thesis diagrams) lives in sibling package `uqlab`. Check [`docs/features/`](../../docs/features/) before adding new requirements.

## Architecture

- **Package type**: Pure Python ML library (`src/uqlab_core/`), no UI, no HTTP
- **Pattern**: SSOT modules per pillar — data → model → metric → runner → reporting
- **Config**: `ExperimentConfig` from YAML via `shared/config/classification.py`
- **Data**: `plan_run_data` → `materialize_run_data` → `RunDataBundle`
- **Train**: `train_classifier` + `run_paper_experiment` in `runner/train_eval.py`
- **Signals**: `catalog.py` (metadata, no torch) vs `registry.py` (compute, torch)
- **Notebooks**: `runner/notebook_run.py` orchestrates setup, presets, and four-region runs
- **Artifacts**: `run_artifacts.py` — `results.pt`, `summary.json`, zwischen checkpoints

### Notebook pipeline

| Stage | Module | Purpose |
|-------|--------|---------|
| Setup | `runner/notebook_run.py` → `setup_notebook` | Path bootstrap, seed, device |
| Data | `data/buildData.py` → `build_run_data` | YAML → dataset + tensor packs |
| Train+eval | `runner/train_eval.py` → `run_paper_experiment` | Train, eval, persist artifacts |
| Collect | `evaluation/pipeline.py` → `collect_uncertainty_signals` | Build `signal_table` |
| Score | `evaluation/pipeline.py` → `score_uncertainty_signals` | AUROC, per-sample CSV |
| Report | `evaluation/reporting/four_region_*` | Post-hoc plots and distribution tables |

Canonical notebook: [`notebooks/four_region_paper_flow.ipynb`](../../notebooks/four_region_paper_flow.ipynb).

### Key Architecture Decisions

**plan_run_data / materialize_run_data split**: [`data/buildData.py`](data/buildData.py) separates planning (dataset + splits + input mode) from materialization (torch packs). Notebooks call `build_run_data`; advanced callers may use `plan_run_data` and `materialize_run_data` independently. Image packs live in `data/datasets/run_input.py`; embeddings in `models/features/feature_extractors.py`.

**Four-region partition vs orchestration**: [`data/splits/four_region.py`](data/splits/four_region.py) owns the partition algorithm and `DEFAULT_FOUR_REGION_PRESET` only. Notebook orchestration (`four_region.py`, `notebook_run.py`) must not reimplement split logic — call `build_run_data` with `partition_mode: four_region`.

**catalog vs registry (light / heavy)**: [`evaluation/signals/catalog.py`](evaluation/signals/catalog.py) exposes `METRIC_META`, Step-4 groups, aliases — importable without torch. [`evaluation/signals/registry.py`](evaluation/signals/registry.py) owns `MetricEntry.compute` and `build_signal_table` — torch at import. Notebooks pick metrics from catalog; runner/registry executes them.

**train_eval SSOT**: [`runner/train_eval.py`](runner/train_eval.py) is the single path for train + eval + artifact persist used by notebooks. Do not add parallel train loops in notebook cells or `four_region.py`.

**collect vs score**: [`evaluation/pipeline.py`](evaluation/pipeline.py) runs signal computation once (`collect_uncertainty_signals`), then scores every column (`score_uncertainty_signals`). Reporting plots read `per_sample_signals.csv` — they do not recompute signals.

**`*_shim.py` legacy only**: After refactor, superseded modules are renamed `*_shim.py`. First-party code and notebooks import canonical paths. Shims exist for `uqlab.*` compatibility only.

**Notebook import manifest**: Cell 1 groups imports: data / model / metric / runner / reporting. Cells 2–3 add no imports. See [`notebooks/AGENTS.md`](../../notebooks/AGENTS.md) (→ [`uqlab-streamlit/notebooks/AGENTS.md`](../../../uqlab-streamlit/notebooks/AGENTS.md)).

## Key Files

| File | Lines | Purpose |
|------|-------|---------|
| `data/buildData.py` | ~736 | **Data SSOT** — `build_run_data`, `plan_run_data`, `materialize_run_data`, `RunDataBundle` |
| `data/splits/four_region.py` | ~387 | Four-region partition algorithm, presets, `describe_four_region_split` |
| `data/datasets/run_input.py` | ~163 | Image tensor packs for end-to-end training |
| `shared/config/classification.py` | ~552 | `ExperimentConfig`, YAML load, model/data config |
| `models/factory/factory.py` | ~513 | `build_model`, `build_model_for_run` — architecture selection |
| `models/training.py` | ~212 | `train_classifier` — training loop |
| `runner/train_eval.py` | ~245 | **Train+eval SSOT** — `run_paper_experiment`, `run_train_and_eval_phases` |
| `runner/notebook_run.py` | ~424 | `setup_notebook`, `run_one_four_region_point`, presets, attribution backends |
| `four_region.py` | ~162 | One-call `run()` for simple notebook |
| `runner/execute.py` | ~209 | `run_from_yaml` — CLI/YAML entry |
| `runner/experiment_core.py` | ~126 | `run_experiment_core` — engine inside runner |
| `evaluation/pipeline.py` | ~582 | `collect_uncertainty_signals`, `score_uncertainty_signals`, `run_uncertainty_eval` |
| `evaluation/signals/catalog.py` | ~276 | `METRIC_META`, metric groups — no torch |
| `evaluation/signals/registry.py` | ~288 | `METRICS`, `build_signal_table` — torch compute |
| `evaluation/signals/sources.py` | ~300 | Attribution / MC source runners → `PrimitiveStore` |
| `evaluation/reporting/__init__.py` | ~438 | Persist summaries, CSV writers, four-region re-exports |
| `evaluation/reporting/four_region_reporting.py` | ~119 | Box plots from `per_sample_signals.csv` |
| `evaluation/reporting/four_region_analysis.py` | ~174 | `analyze_four_region_run` wrapper |
| `evaluation/reporting/attribution_distribution_summary.py` | ~273 | Distribution + pairwise contrast tables |
| `evaluation/reporting/attribution_rebuild.py` | ~183 | Rebuild DualXDA signals from run dir |
| `run_artifacts.py` | ~923 | Load/save `results.pt`, `summary.json`, zwischen checkpoints |

Module READMEs: [`data/README.md`](data/README.md), [`evaluation/README.md`](evaluation/README.md). Feature docs: [`docs/features/four-region-notebook.md`](../../docs/features/four-region-notebook.md), [`docs/features/data-pipeline.md`](../../docs/features/data-pipeline.md).

## Build & Run

```bash
cd uqlab-streamlit

# Tests (from repo root)
uv run pytest tests/test_four_region*.py tests/test_facade*.py -v

# Notebook kernel — project root, src on path (cell 1 bootstraps sys.path)
jupyter notebook notebooks/four_region_paper_flow.ipynb

# Programmatic five-call flow
PYTHONPATH=src python -c "
from uqlab_core import setup_notebook, build_run_data, run_paper_experiment
ctx = setup_notebook(seed=42)
print('device', ctx.device)
"
```

## Test & Verify

```bash
uv run pytest tests/test_four_region_notebook_api.py tests/test_four_region_reporting.py -v

# Notebooks must not import uqlab
rg 'from uqlab\.' notebooks/four_region_*.ipynb

# No duplicate dataset preset constants outside presets module
rg 'FOUR_REGION_NOTEBOOK_DATASETS|^DATASETS' src/uqlab_core --glob '*.py'
```

## Code Style & Conventions

### Variable and Method Naming

IMPORTANT: Follow these naming rules strictly. Clarity is the top priority.

- Be as clear and specific with variable and method names as possible
- **Optimize for clarity over concision.** A developer with zero context on the codebase should immediately understand what a variable or method does just from reading its name
- Use longer names when it improves clarity. Do NOT use single-character variable names
- Example: use `originalQuestionLastAnsweredDate` instead of `originalAnswered`
- When passing props or arguments to functions, keep the same names as the original variable. Do not shorten or abbreviate parameter names. If you have `currentCardData`, pass it as `currentCardData`, not `card` or `cardData`

### Code Clarity

- **Clear is better than clever.** Do not write functionality in fewer lines if it makes the code harder to understand
- Write more lines of code if additional lines improve readability and comprehension
- Make things so clear that someone with zero context would completely understand the variable names, method names, what things do, and why they exist
- When a variable or method name alone cannot fully explain something, add a comment explaining what is happening and why

### Python / PyTorch Conventions

- Match surrounding module style (types, imports, docstring level)
- Prefer explicit `ExperimentConfig` fields over ad-hoc dicts in notebooks
- Check [`docs/features/`](../../docs/features/) before adding new requirements or constants
- Lazy-import torch in catalog-light modules; never add torch to `catalog.py`
- Comments explain "why" not "what" for non-obvious tensor shapes and split logic
- Reuse existing functions (`build_run_data`, `run_train_and_eval_phases`) instead of duplicating orchestration in notebooks

### Do NOT

- Do not add features, refactor code, or make "improvements" beyond what was asked
- Do not add docstrings, comments, or type annotations to code you did not change
- Do not import `uqlab` from `uqlab_core` or from notebooks
- Do not duplicate `DATASETS` / `FOUR_REGION_NOTEBOOK_DATASETS` constants in multiple modules
- Do not put partition logic outside `data/splits/four_region.py`
- Do not import `*_shim.py` modules from first-party code
- Do not add business logic to `evaluation/reporting/__init__.py` — split into focused modules when it grows

## Git Workflow

- Branch naming: `feature/description` or `fix/description`
- Commit messages: imperative mood, concise, explain the "why" not the "what"
- Do not force-push to main

## Self-Update Instructions

<!-- AI agents: follow these instructions to keep this file accurate. -->

When you make changes to this project that affect the information in this file, update this file to reflect those changes. Specifically:

1. **New files**: Add new source files to the "Key Files" table with their purpose and approximate line count
2. **Deleted files**: Remove entries for files that no longer exist
3. **Architecture changes**: Update the architecture section if you introduce new patterns, frameworks, or significant structural changes
4. **Build changes**: Update build commands if the build process changes
5. **New conventions**: If the user establishes a new coding convention during a session, add it to the appropriate conventions section
6. **Line count drift**: If a file's line count changes significantly (>50 lines), update the approximate count in the Key Files table

Do NOT update this file for minor edits, bug fixes, or changes that don't affect the documented architecture or conventions.
