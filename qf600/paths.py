from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    figures_dir: Path
    tables_dir: Path
    reports_dir: Path
    deciles_dir: Path
    monthly_dir: Path
    smoothed_dir: Path
    merged_final: Path
    signals_panel: Path
    features_used: Path
    oos_predictions: Path
    ls_deciles_ew: Path
    ls_deciles_ew_smooth: Path
    ls_deciles_w_smooth: Path
    ls_ew: Path
    ls_ew_smooth: Path
    ls_w_smooth: Path
    fsrr_ls: Path
    ls_monthly: Path
    ls_monthly_vw: Path
    feature_importance_fig: Path
    ls_cum_fig: Path
    sharpe_bar_fig: Path
    cum_comparison_fig: Path
    segmented_sharpe_fig: Path
    sharpe_summary: Path
    segmented_sharpe_table: Path
    ff5_alpha_table: Path
    ff5_alpha_report: Path


def get_paths() -> ProjectPaths:
    project_root = PROJECT_ROOT
    raw_dir = project_root / "data" / "raw"
    interim_dir = project_root / "data" / "interim"
    processed_dir = project_root / "data" / "processed"
    figures_dir = project_root / "results" / "figures"
    tables_dir = project_root / "results" / "tables"
    reports_dir = project_root / "results" / "reports"
    deciles_dir = tables_dir / "deciles"
    monthly_dir = tables_dir / "monthly"
    smoothed_dir = tables_dir / "smoothed"

    return ProjectPaths(
        project_root=project_root,
        raw_dir=raw_dir,
        interim_dir=interim_dir,
        processed_dir=processed_dir,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
        reports_dir=reports_dir,
        deciles_dir=deciles_dir,
        monthly_dir=monthly_dir,
        smoothed_dir=smoothed_dir,
        merged_final=interim_dir / "merged_final.csv",
        signals_panel=interim_dir / "signals_panel.csv",
        features_used=processed_dir / "features_used.csv",
        oos_predictions=processed_dir / "oos_predictions.csv",
        ls_deciles_ew=deciles_dir / "ls_deciles_EW.csv",
        ls_deciles_ew_smooth=deciles_dir / "ls_deciles_EW_SMOOTH.csv",
        ls_deciles_w_smooth=deciles_dir / "ls_deciles_W_SMOOTH.csv",
        ls_ew=smoothed_dir / "ls_EW.csv",
        ls_ew_smooth=smoothed_dir / "ls_EW_SMOOTH.csv",
        ls_w_smooth=smoothed_dir / "ls_W_SMOOTH.csv",
        fsrr_ls=smoothed_dir / "fsrr_ls.csv",
        ls_monthly=monthly_dir / "ls_monthly.csv",
        ls_monthly_vw=monthly_dir / "ls_monthly_vw.csv",
        feature_importance_fig=figures_dir / "feature_importance_top20.png",
        ls_cum_fig=figures_dir / "ls_cum_curve.png",
        sharpe_bar_fig=figures_dir / "sharpe_enhanced_bar.png",
        cum_comparison_fig=figures_dir / "cum_ls_comparison.png",
        segmented_sharpe_fig=figures_dir / "segmented_sharpe.png",
        sharpe_summary=tables_dir / "sharpe_summary.csv",
        segmented_sharpe_table=tables_dir / "segmented_sharpe.csv",
        ff5_alpha_table=tables_dir / "ff5_alpha_summary.csv",
        ff5_alpha_report=reports_dir / "ff5_alpha_summary.txt",
    )


def ensure_output_dirs(paths: ProjectPaths) -> None:
    for directory in [
        paths.interim_dir,
        paths.processed_dir,
        paths.figures_dir,
        paths.tables_dir,
        paths.reports_dir,
        paths.deciles_dir,
        paths.monthly_dir,
        paths.smoothed_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def require_files(paths: Iterable[Path]) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        joined = ", ".join(relative_to_root(path) for path in missing)
        raise FileNotFoundError(f"Missing required input files: {joined}")


def relative_to_root(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()

