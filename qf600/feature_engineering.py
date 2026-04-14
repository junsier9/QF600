from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .signal_engineering import safe_div


def prepare_training_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    panel = panel.copy()
    panel.columns = [c.upper() for c in panel.columns]
    panel["DATE"] = pd.to_datetime(panel["DATE"], errors="coerce") + pd.offsets.MonthEnd(0)
    panel = panel.dropna(subset=["DATE", "PERMNO", "RET"]).copy()

    factor_cols_all = [c for c in ["MKTRF", "SMB", "HML", "RMW", "CMA", "UMD", "RF", "EXCESS_RET"] if c in panel.columns]
    if "EXCESS_RET" not in panel.columns and "RF" in panel.columns:
        panel["EXCESS_RET"] = panel["RET"] - panel["RF"]

    return panel, factor_cols_all


def add_features(panel: pd.DataFrame, cols: list[str], max_pairwise: int, lags: tuple[int, ...] = (1, 12)) -> pd.DataFrame:
    df = panel.copy()
    for col in cols:
        series = pd.to_numeric(df[col], errors="coerce")
        df[f"{col}_LOG"] = np.log(series.where(series > 0))
        df[f"{col}_G"] = df.groupby("PERMNO")[col].transform(lambda x: x.pct_change())
        df[f"{col}_RANK"] = df.groupby("DATE")[col].transform(lambda x: x.rank(pct=True))
        for lag in lags:
            df[f"{col}_L{lag}"] = df.groupby("PERMNO")[col].shift(lag)

    rng = np.random.default_rng(2025)
    pairs = list(itertools.combinations(cols, 2))
    rng.shuffle(pairs)
    for left, right in pairs[:max_pairwise]:
        df[f"{left}__x__{right}"] = pd.to_numeric(df[left], errors="coerce") * pd.to_numeric(df[right], errors="coerce")
        df[f"{left}__div__{right}"] = safe_div(df[left], df[right])

    return df


def cs_winsorize_z(df: pd.DataFrame, cols: list[str], p: float = 0.01) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        low = out.groupby("DATE")[col].transform(lambda x: x.quantile(p))
        high = out.groupby("DATE")[col].transform(lambda x: x.quantile(1 - p))
        out[col] = out[col].clip(low, high)
        mean = out.groupby("DATE")[col].transform("mean")
        std = out.groupby("DATE")[col].transform("std").replace(0, np.nan)
        out[col] = (out[col] - mean) / std
    return out


def drop_high_na(df: pd.DataFrame, cols: list[str], thr: float = 0.5) -> list[str]:
    return [col for col in cols if df[col].isna().mean() <= thr]


def build_feature_frame(panel: pd.DataFrame, factor_cols_all: list[str], max_pairwise: int) -> tuple[pd.DataFrame, list[str]]:
    seed_candidates = [
        "BM",
        "CFP",
        "EP",
        "DPY",
        "ROE",
        "ROA",
        "GP",
        "CFOA",
        "INV",
        "CAPX_AT",
        "SALE_G",
        "DP_AT",
        "LEV",
        "CASH",
        "DP_COVER",
        "SIZE",
        "ASSET_SCALE",
        "AT",
        "SALE",
        "NI",
        "CEQ",
        "LT",
        "OANCF",
        "DP",
        "CAPX",
        "CHE",
        "MKVALT",
    ]
    seeds = [col for col in seed_candidates if col in panel.columns]
    if len(seeds) < 6:
        raise ValueError(f"Too few seed variables available for training: {len(seeds)}")

    auto = add_features(panel, seeds, max_pairwise=max_pairwise, lags=(1, 12))
    numeric_cols = [col for col in auto.columns if col not in ["PERMNO", "DATE"] and np.issubdtype(auto[col].dtype, np.number)]
    protected = {"RET", "EXCESS_RET", *factor_cols_all}
    feature_cols_raw = [col for col in numeric_cols if col not in protected]

    auto_std = cs_winsorize_z(auto, feature_cols_raw, p=0.01)
    feature_cols = drop_high_na(auto_std, feature_cols_raw, thr=0.5)
    return auto_std, feature_cols

