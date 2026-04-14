from __future__ import annotations

import numpy as np
import pandas as pd


def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    out = a / b
    out[~np.isfinite(out)] = np.nan
    return out


def build_signals_panel(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    df.columns = [c.strip().upper() for c in df.columns]

    if "DATE" not in df.columns:
        date_like = [c for c in df.columns if "DATE" in c]
        if not date_like:
            raise ValueError("Could not find a date column.")
        df = df.rename(columns={date_like[0]: "DATE"})

    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce") + pd.offsets.MonthEnd(0)
    df = df.dropna(subset=["DATE"]).copy()

    required_cols = ["PERMNO", "DATE", "RET", "RF"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    cols = set(df.columns)
    has = lambda *names: all(name in cols for name in names)
    signals: dict[str, pd.Series] = {}

    if has("CEQ", "MKVALT"):
        signals["BM"] = safe_div(df["CEQ"], df["MKVALT"])
    if has("OANCF", "MKVALT"):
        signals["CFP"] = safe_div(df["OANCF"], df["MKVALT"])
    if has("NI", "MKVALT"):
        signals["EP"] = safe_div(df["NI"], df["MKVALT"])
    if has("DVC", "MKVALT"):
        signals["DPY"] = safe_div(df["DVC"], df["MKVALT"])

    if has("NI", "CEQ"):
        signals["ROE"] = safe_div(df["NI"], df["CEQ"])
    if has("NI", "AT"):
        signals["ROA"] = safe_div(df["NI"], df["AT"])
    if has("SALE", "AT"):
        gp_num = df["SALE"] - df["DP"] if "DP" in cols else df["SALE"]
        signals["GP"] = safe_div(gp_num, df["AT"])
    if has("OANCF", "AT"):
        signals["CFOA"] = safe_div(df["OANCF"], df["AT"])

    if has("AT"):
        signals["INV"] = df.groupby("PERMNO")["AT"].transform(lambda x: x.pct_change())
    if has("CAPX", "AT"):
        signals["CAPX_AT"] = safe_div(df["CAPX"], df["AT"])
    if has("SALE"):
        signals["SALE_G"] = df.groupby("PERMNO")["SALE"].transform(lambda x: x.pct_change())
    if has("DP", "AT"):
        signals["DP_AT"] = safe_div(df["DP"], df["AT"])

    if has("LT", "AT"):
        signals["LEV"] = safe_div(df["LT"], df["AT"])
    if has("CHE", "AT"):
        signals["CASH"] = safe_div(df["CHE"], df["AT"])
    if has("DP", "NI"):
        signals["DP_COVER"] = safe_div(df["DP"], df["NI"])

    if "MKVALT" in cols:
        market_cap = pd.to_numeric(df["MKVALT"], errors="coerce")
        signals["SIZE"] = np.log(market_cap.where(market_cap > 0))
    if "AT" in cols:
        assets = pd.to_numeric(df["AT"], errors="coerce")
        signals["ASSET_SCALE"] = np.log(assets.where(assets > 0))

    for name, values in signals.items():
        df[name] = pd.to_numeric(values, errors="coerce")

    signal_cols = list(signals.keys())
    if not signal_cols:
        raise ValueError("No signals could be built from the available columns.")

    numeric_signals = []
    for col in signal_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if np.issubdtype(df[col].dtype, np.number):
            numeric_signals.append(col)

    for col in numeric_signals:
        low = df.groupby("DATE")[col].transform(lambda x: x.quantile(0.01))
        high = df.groupby("DATE")[col].transform(lambda x: x.quantile(0.99))
        df[col] = df[col].clip(lower=low, upper=high)

        mean = df.groupby("DATE")[col].transform("mean")
        std = df.groupby("DATE")[col].transform("std").replace(0, np.nan)
        df[f"{col}_Z"] = (df[col] - mean) / std

    for col in numeric_signals:
        df[f"{col}_L12"] = df.groupby("PERMNO")[col].shift(12)

    df["EXCESS_RET"] = df["RET"] - df["RF"]
    keep = (
        ["PERMNO", "DATE", "RET"]
        + numeric_signals
        + [f"{col}_Z" for col in numeric_signals]
        + [col for col in ["MKVALT", "EXCESS_RET", "MKTRF", "SMB", "HML", "RMW", "CMA", "UMD", "RF"] if col in df.columns]
        + [col for col in df.columns if col.endswith("_L12")]
    )

    out = df[keep].sort_values(["DATE", "PERMNO"]).reset_index(drop=True)
    return out, numeric_signals
