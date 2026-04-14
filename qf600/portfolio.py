from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm


def deciles_by_score(scores: pd.Series, n: int = 10) -> pd.Series:
    return pd.qcut(scores.rank(method="first"), n, labels=False, duplicates="drop") + 1


def build_ls_equal_weight(df: pd.DataFrame, target_col: str, score_col: str, label: str) -> pd.DataFrame:
    out = df.copy()
    out["DECILE"] = out.groupby("DATE")[score_col].transform(deciles_by_score)
    table = out.groupby(["DATE", "DECILE"])[target_col].mean().unstack().sort_index()
    table[f"{label}_LS"] = table[10] - table[1]
    return table


def build_ls_weighted_abs_smooth(df: pd.DataFrame, target_col: str, mcap_col: str | None = None) -> pd.DataFrame:
    out = df.copy()
    out["DECILE"] = out.groupby("DATE")["PRED_SMOOTH"].transform(deciles_by_score)

    def weighted_mean(group: pd.DataFrame) -> float:
        weights = np.abs(group["PRED_SMOOTH"]).astype(float)
        if mcap_col and mcap_col in group.columns:
            weights = weights * pd.to_numeric(group[mcap_col], errors="coerce").clip(lower=0).fillna(0.0)
        total = weights.sum()
        if total == 0 or not np.isfinite(total):
            return np.nan
        return float((weights * group[target_col]).sum() / total)

    table = out.groupby(["DATE", "DECILE"]).apply(weighted_mean).unstack().sort_index()
    table["W_SMOOTH_LS"] = table[10] - table[1]
    return table


def ml_value_weighted_ls_from_oos(oos_df: pd.DataFrame, target_col: str) -> pd.Series | None:
    if "MKVALT" not in oos_df.columns:
        return None

    df = oos_df.copy()
    df["MKVALT"] = pd.to_numeric(df["MKVALT"], errors="coerce").clip(lower=0)
    df["DECILE"] = df.groupby("DATE")["PRED"].transform(deciles_by_score)

    def weighted_mean(group: pd.DataFrame) -> float:
        weights = group["MKVALT"].replace(0, np.nan)
        weights = weights / weights.sum()
        return float((weights * group[target_col]).sum())

    vw = df.groupby(["DATE", "DECILE"]).apply(weighted_mean).unstack().sort_index()
    if 1 not in vw.columns or 10 not in vw.columns:
        return None
    vw["LS"] = vw[10] - vw[1]
    return vw["LS"]


def decile_ls(df_month: pd.DataFrame, col: str) -> float:
    values = pd.to_numeric(df_month[col], errors="coerce")
    if values.isna().all():
        return np.nan
    buckets = pd.qcut(values.rank(method="first"), 10, labels=False, duplicates="drop")
    grouped = df_month.groupby(buckets)["EXCESS_RET"].mean()
    if grouped.shape[0] < 2:
        return np.nan
    return float(grouped.iloc[-1] - grouped.iloc[0])


def compute_fsrr(auto_std: pd.DataFrame, feature_cols: list[str], fsrr_window: int) -> pd.Series:
    df = auto_std.copy()
    df["EXCESS_RET"] = df["RET"] - df["RF"]

    ls_dict: dict[str, pd.Series] = {}
    for col in tqdm(feature_cols, desc="FSRR signal ranking"):
        ls_dict[col] = df.groupby("DATE", group_keys=False).apply(lambda x: decile_ls(x, col))

    ls_df = pd.DataFrame(ls_dict)
    tvals = ls_df.rolling(fsrr_window).apply(lambda x: np.mean(x) / np.std(x) * np.sqrt(len(x)), raw=True)

    selected: dict[pd.Timestamp, float] = {}
    for date in tvals.index:
        valid = tvals.loc[date].dropna()
        if valid.empty:
            continue
        top_n = max(1, int(len(valid) * 0.1))
        top_cols = valid.nlargest(top_n).index
        selected[date] = float(ls_df.loc[date, top_cols].mean())

    return pd.Series(selected, name="FSRR_LS")

