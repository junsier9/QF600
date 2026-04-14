from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .paths import ProjectPaths, ensure_output_dirs, get_paths, relative_to_root, require_files


@dataclass(frozen=True)
class TrainingConfig:
    use_gpu: bool = False
    window_months: int = 120
    fsrr_window: int = 60
    max_pairwise: int = 50


def run_merge_pipeline(paths: ProjectPaths | None = None) -> pd.DataFrame:
    from .merge_data import build_merged_panel, load_raw_data

    paths = paths or get_paths()
    ensure_output_dirs(paths)
    datasets = load_raw_data(paths)
    merged = build_merged_panel(
        datasets["crsp"],
        datasets["comp"],
        datasets["ccm"],
        datasets["fama"],
    )
    merged.to_csv(paths.merged_final, index=False)
    return merged


def run_signal_pipeline(paths: ProjectPaths | None = None) -> tuple[pd.DataFrame, list[str]]:
    from .signal_engineering import build_signals_panel

    paths = paths or get_paths()
    ensure_output_dirs(paths)
    require_files([paths.merged_final])

    merged = pd.read_csv(paths.merged_final)
    signals_panel, signal_names = build_signals_panel(merged)
    signals_panel.to_csv(paths.signals_panel, index=False)
    return signals_panel, signal_names


def run_training_pipeline(config: TrainingConfig, paths: ProjectPaths | None = None) -> dict[str, object]:
    from .feature_engineering import build_feature_frame, prepare_training_panel
    from .modeling import rolling_train_predict
    from .portfolio import (
        build_ls_equal_weight,
        build_ls_weighted_abs_smooth,
        compute_fsrr,
        deciles_by_score,
        ml_value_weighted_ls_from_oos,
    )
    from .reporting import (
        run_ff5_regression,
        save_comparison_plot,
        save_feature_importance_plot,
        save_ls_curve,
        save_segmented_sharpe_plot,
        save_sharpe_bar,
        sharpe_deoverlap,
        sharpe_monthly,
        sharpe_yearly,
        split_sharpe,
    )

    paths = paths or get_paths()
    ensure_output_dirs(paths)
    require_files([paths.signals_panel])

    panel = pd.read_csv(paths.signals_panel)
    panel, factor_cols_all = prepare_training_panel(panel)
    auto_std, feature_cols = build_feature_frame(panel, factor_cols_all, max_pairwise=config.max_pairwise)
    pd.Series(feature_cols, name="feature").to_csv(paths.features_used, index=False)

    oos, feature_importance_all, target_col = rolling_train_predict(
        auto_std,
        feature_cols,
        window_months=config.window_months,
        use_gpu=config.use_gpu,
    )
    oos["PRED_SMOOTH"] = (
        oos.sort_values(["PERMNO", "DATE"]).groupby("PERMNO")["PRED"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    )
    oos.to_csv(paths.oos_predictions, index=False)

    ew_table = build_ls_equal_weight(oos, target_col, score_col="PRED", label="EW")
    ew_smooth_table = build_ls_equal_weight(oos, target_col, score_col="PRED_SMOOTH", label="EW_SMOOTH")
    w_smooth_table = build_ls_weighted_abs_smooth(oos, target_col)

    ew_table.to_csv(paths.ls_deciles_ew)
    ew_smooth_table.to_csv(paths.ls_deciles_ew_smooth)
    w_smooth_table.to_csv(paths.ls_deciles_w_smooth)

    ls_ew = ew_table["EW_LS"].rename("EW_LS")
    ls_ew_smooth = ew_smooth_table["EW_SMOOTH_LS"].rename("EW_SMOOTH_LS")
    ls_w_smooth = w_smooth_table["W_SMOOTH_LS"].rename("W_SMOOTH_LS")
    ls_ew.to_csv(paths.ls_ew)
    ls_ew_smooth.to_csv(paths.ls_ew_smooth)
    ls_w_smooth.to_csv(paths.ls_w_smooth)

    oos["DECILE"] = oos.groupby("DATE")["PRED"].transform(deciles_by_score)
    ls_monthly = oos.groupby(["DATE", "DECILE"])[target_col].mean().reset_index().pivot(index="DATE", columns="DECILE", values=target_col)
    ls_monthly["LS"] = ls_monthly[10] - ls_monthly[1]
    ls_monthly.to_csv(paths.ls_monthly)

    ml_vw_ls = ml_value_weighted_ls_from_oos(oos, target_col)
    if ml_vw_ls is not None:
        ml_vw_ls.to_csv(paths.ls_monthly_vw)

    fsrr = compute_fsrr(auto_std, feature_cols, fsrr_window=config.fsrr_window)
    fsrr.to_csv(paths.fsrr_ls)

    save_feature_importance_plot(feature_importance_all, paths.feature_importance_fig)
    save_ls_curve(ls_monthly["LS"], paths.ls_cum_fig)
    save_comparison_plot(ls_monthly["LS"], fsrr, paths.cum_comparison_fig)

    enhanced_rows = [
        {"Portfolio": "ML_EW", "Metric": "Monthly (enhanced)", "Sharpe": sharpe_monthly(ls_ew)},
        {"Portfolio": "ML_EW_SMOOTH", "Metric": "Monthly (enhanced)", "Sharpe": sharpe_monthly(ls_ew_smooth)},
        {"Portfolio": "ML_W_SMOOTH", "Metric": "Monthly (enhanced)", "Sharpe": sharpe_monthly(ls_w_smooth)},
    ]
    save_sharpe_bar(enhanced_rows, paths.sharpe_bar_fig)

    summary_rows: list[list[object]] = [
        ["ML_EW", "Monthly", sharpe_monthly(ls_monthly["LS"])],
        ["ML_EW_SMOOTH", "Monthly", sharpe_monthly(ls_ew_smooth)],
        ["ML_W_SMOOTH", "Monthly", sharpe_monthly(ls_w_smooth)],
        ["ML_EW", "Yearly", sharpe_yearly(ls_monthly["LS"])],
        ["ML_EW", "De-overlap(6m)", sharpe_deoverlap(ls_monthly["LS"], step=6)],
        ["FSRR_EW", "Monthly", sharpe_monthly(fsrr)],
        ["FSRR_EW", "Yearly", sharpe_yearly(fsrr)],
        ["FSRR_EW", "De-overlap(6m)", sharpe_deoverlap(fsrr, step=6)],
    ]
    if ml_vw_ls is not None:
        summary_rows.extend(
            [
                ["ML_VW", "Monthly", sharpe_monthly(ml_vw_ls)],
                ["ML_VW", "Yearly", sharpe_yearly(ml_vw_ls)],
                ["ML_VW", "De-overlap(6m)", sharpe_deoverlap(ml_vw_ls, step=6)],
            ]
        )
    sharpe_summary = pd.DataFrame(summary_rows, columns=["Portfolio", "Metric", "Sharpe"])
    sharpe_summary.to_csv(paths.sharpe_summary, index=False)

    segmented = pd.concat(
        {
            "ML_EW": split_sharpe(ls_monthly["LS"]),
            "ML_EW_SMOOTH": split_sharpe(ls_ew_smooth),
            "ML_W_SMOOTH": split_sharpe(ls_w_smooth),
            "FSRR_EW": split_sharpe(fsrr),
        },
        axis=1,
    )
    if ml_vw_ls is not None:
        segmented["ML_VW"] = split_sharpe(ml_vw_ls)
    save_segmented_sharpe_plot(segmented, paths.segmented_sharpe_fig)
    segmented.T.reset_index().rename(columns={"index": "Portfolio"}).to_csv(paths.segmented_sharpe_table, index=False)

    ff5_rows: list[list[object]] = []
    ff5_reports: list[str] = []
    ff5_targets = [
        ("ML_EW", ls_monthly["LS"]),
        ("ML_EW_SMOOTH", ls_ew_smooth),
        ("ML_W_SMOOTH", ls_w_smooth),
        ("FSRR_EW", fsrr),
    ]
    if ml_vw_ls is not None:
        ff5_targets.append(("ML_VW", ml_vw_ls))

    for name, series in ff5_targets:
        result = run_ff5_regression(series, panel)
        if result is None:
            continue
        ff5_rows.append([name, result.params["const"], result.tvalues["const"]])
        report_path = paths.reports_dir / f"ff5_{name}_summary.txt"
        report_path.write_text(str(result.summary()), encoding="utf-8")
        ff5_reports.append(f"{name}: alpha={result.params['const']:.6f}, t={result.tvalues['const']:.2f}")

    if ff5_rows:
        ff5_alpha = pd.DataFrame(ff5_rows, columns=["Portfolio", "Alpha", "t(Alpha)"])
        ff5_alpha.to_csv(paths.ff5_alpha_table, index=False)
        paths.ff5_alpha_report.write_text("\n".join(ff5_reports), encoding="utf-8")

    return {
        "paths": paths,
        "panel": panel,
        "auto_std": auto_std,
        "feature_cols": feature_cols,
        "oos": oos,
        "ls_monthly": ls_monthly,
        "fsrr": fsrr,
        "use_gpu": config.use_gpu,
    }


def training_summary_lines(result: dict[str, object]) -> list[str]:
    paths = result["paths"]
    assert isinstance(paths, ProjectPaths)
    use_gpu = bool(result["use_gpu"])
    return [
        f"Saved feature list to {relative_to_root(paths.features_used)}",
        f"Saved predictions to {relative_to_root(paths.oos_predictions)}",
        f"Saved sharpe summary to {relative_to_root(paths.sharpe_summary)}",
        f"Saved figures under {relative_to_root(paths.figures_dir)}",
        f"Training device: {'GPU' if use_gpu else 'CPU'}",
    ]
