from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm


def sharpe_monthly(series: pd.Series) -> float:
    series = series.dropna()
    std = series.std()
    return float(np.sqrt(12) * series.mean() / std) if std else np.nan


def sharpe_yearly(series: pd.Series) -> float:
    yearly = series.resample("YE").sum().dropna()
    std = yearly.std()
    return float(yearly.mean() / std) if std else np.nan


def sharpe_deoverlap(series: pd.Series, step: int = 6) -> float:
    sampled = series.iloc[::step].dropna()
    std = sampled.std()
    return float(np.sqrt(12 / step) * sampled.mean() / std) if std else np.nan


def save_feature_importance_plot(feature_importance_all: list[pd.DataFrame], output_path) -> None:
    fi_all = pd.concat(feature_importance_all)
    fi_mean = fi_all.groupby("feature")["importance"].mean().sort_values(ascending=False)
    top20 = fi_mean.head(20)
    plt.figure(figsize=(8, 6))
    sns.barplot(x=top20.values, y=top20.index, orient="h")
    plt.title("Top 20 Feature Importances (avg over months)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_ls_curve(series: pd.Series, output_path) -> None:
    cum = (1 + series.fillna(0)).cumprod()
    ax = cum.plot(figsize=(8, 4), title="Long-Short Cumulative Return (Monthly)")
    ax.figure.tight_layout()
    ax.figure.savefig(output_path, dpi=300)
    plt.close(ax.figure)


def run_ff5_regression(series: pd.Series, panel: pd.DataFrame):
    base_factor_cols = ["MKTRF", "SMB", "HML", "RMW", "CMA", "RF"]
    if not all(col in panel.columns for col in base_factor_cols):
        return None

    factor_cols = ["DATE", "MKTRF", "SMB", "HML", "RMW", "CMA", "RF"]
    if "UMD" in panel.columns:
        factor_cols.insert(-1, "UMD")

    factors = panel[factor_cols].drop_duplicates("DATE").set_index("DATE").sort_index()
    y = series.dropna()
    factors = factors.reindex(y.index)
    x = factors[["MKTRF", "SMB", "HML", "RMW", "CMA"]].copy()
    if "UMD" in factors.columns and factors["UMD"].notna().any():
        x["UMD"] = factors["UMD"]
    x = sm.add_constant(x)
    return sm.OLS(y, x, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": 3})


def save_comparison_plot(ml_ls: pd.Series, fsrr_ls: pd.Series, output_path) -> None:
    plt.figure(figsize=(8, 5))
    (1 + ml_ls).cumprod().plot(label="LightGBM (EW)")
    (1 + fsrr_ls).cumprod().plot(label="Recursive Sorting (FSRR, EW)")
    plt.legend()
    plt.title("Cumulative LS Return Comparison")
    plt.ylabel("Growth of $1")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def split_sharpe(series: pd.Series) -> pd.Series:
    pre = series[series.index < "2000-01-01"]
    post = series[series.index >= "2000-01-01"]
    return pd.Series({"pre2000": sharpe_monthly(pre), "post2000": sharpe_monthly(post)})


def save_segmented_sharpe_plot(segmented: pd.DataFrame, output_path) -> None:
    ax = segmented.T.plot(kind="bar", figsize=(8, 5))
    ax.set_title("Segmented Sharpe (Monthly, pre-2000 vs post-2000)")
    ax.set_ylabel("Sharpe")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close(ax.figure)


def save_sharpe_bar(rows: list[dict[str, float]], output_path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [rows[0]["Sharpe"], rows[1]["Sharpe"], rows[2]["Sharpe"]]
    labels = ["EW", "EW_SMOOTH", "W_SMOOTH"]
    ax.bar(labels, vals)
    ax.set_title("Sharpe Comparison (Enhanced Portfolios)")
    ax.set_ylabel("Annualized Sharpe")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
