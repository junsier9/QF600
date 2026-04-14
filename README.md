# QF600 Asset Pricing Project

This repository packages a QF600 asset-pricing course project into a public, GitHub-ready research repo. It combines a structured Python pipeline, reproducible scripts, and a lightweight reference notebook for reviewing saved results without rerunning the full workflow.

The project focuses on a machine-learning asset-pricing workflow built on CRSP / Compustat style inputs: data merging, signal construction, rolling LightGBM prediction, portfolio sorting, and post-hoc performance analysis.

## Highlights

- Structured package layout under `qf600/` instead of notebook-only logic
- Thin command-line scripts for the full end-to-end pipeline
- Public-safe repo layout: licensed raw data and oversized interim files are excluded from Git
- Saved result tables and figures included for quick review
- Git LFS configured for the reusable out-of-sample prediction file

## Project workflow

The runnable pipeline is script-first:

1. [`scripts/01_merge_data.py`](scripts/01_merge_data.py)
2. [`scripts/02_build_signals.py`](scripts/02_build_signals.py)
3. [`scripts/03_train_evaluate.py`](scripts/03_train_evaluate.py)

For browsing outputs without rerunning the pipeline, use:

- [`notebooks/results_reference.ipynb`](notebooks/results_reference.ipynb)

## What This Repo Contains

- `qf600.merge_data`: raw dataset loading and CRSP/Compustat/CCM/Fama-French merging
- `qf600.signal_engineering`: firm-characteristic signal construction and panel export
- `qf600.feature_engineering`: training-panel cleanup and ML feature expansion
- `qf600.modeling`: rolling LightGBM training and out-of-sample prediction
- `qf600.portfolio`: decile portfolios, long-short series, and FSRR strategy logic
- `qf600.reporting`: Sharpe summaries, FF5 regressions, and saved figures
- `qf600.pipeline`: orchestration layer used by the scripts

## Repository layout

```text
QF600/
  qf600/              # Reusable package modules (paths, merge, signals, modeling, reporting)
  scripts/            # Thin command-line entry points
  notebooks/          # One lightweight notebook for result inspection only
  data/
    raw/              # Local licensed inputs (not tracked)
    interim/          # Large intermediate files (ignored)
    processed/        # Keepable derived outputs; oos_predictions.csv uses Git LFS
  results/
    figures/          # Final plots for reports/README
    tables/           # Portfolio return tables and summaries
    reports/          # Text summaries and notes
  pyproject.toml      # Package metadata for editable installs
  environment.yml     # Recommended Conda environment
  requirements.txt    # Lightweight pip fallback
```

## Data policy

The project depends on CRSP / Compustat style data that is typically license-restricted. Those raw files are expected locally under `data/raw/`, but they are intentionally not committed to GitHub.

Expected local filenames:

- `data/raw/CRSP.csv`
- `data/raw/Compustat.csv`
- `data/raw/ccm.csv`
- `data/raw/fama.csv`

If any file is missing, `scripts/01_merge_data.py` now stops early with a clear error telling you which path to fill.

## Environment setup

### Option 1: Conda

```bash
conda env create -f environment.yml
conda activate qf600
pip install -e .
jupyter lab
```

## Script workflow

If you want a non-notebook pipeline, run:

```bash
python scripts/01_merge_data.py
python scripts/02_build_signals.py
python scripts/03_train_evaluate.py
```

Optional GPU run:

```bash
python scripts/03_train_evaluate.py --use-gpu
```

Outputs will be written into:

- `data/interim/` for large intermediate panels
- `data/processed/` for reusable derived outputs
- `results/tables/` and `results/figures/` for final review artifacts

### Option 2: pip

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
jupyter lab
```

## Git LFS note

The derived file `data/processed/oos_predictions.csv` is configured in [`.gitattributes`](.gitattributes) for Git LFS. Before your first push, make sure Git LFS is installed locally:

```bash
git lfs install
```

Raw data under `data/raw/` and the large intermediate files under `data/interim/` are ignored by Git on purpose.

## Runtime note

The training pipeline defaults to CPU mode so the project is easier to reproduce on a fresh machine. If you have a local LightGBM GPU/OpenCL setup, run `python scripts/03_train_evaluate.py --use-gpu`.

## GitHub-ready checklist

This repository is organized so that a plain `git add .` will not pick up licensed raw data or oversized intermediate files.

Typical first-time Git workflow:

```bash
git init -b main
git lfs install
git add .
git commit -m "Initial project structure"
```

Then create a GitHub repository and push `main` to it.

## Current outputs

Representative artifacts already included in the repository:

- Cumulative long-short return: [`results/figures/ls_cum_curve.png`](results/figures/ls_cum_curve.png)
- Feature importance summary: [`results/figures/feature_importance_top20.png`](results/figures/feature_importance_top20.png)
- Decile and long-short tables: [`results/tables/`](results/tables)
- FF5 regression summary: [`results/reports/ff5_alpha_summary.txt`](results/reports/ff5_alpha_summary.txt)

![Long-short cumulative return](results/figures/ls_cum_curve.png)

![Top 20 feature importances](results/figures/feature_importance_top20.png)
