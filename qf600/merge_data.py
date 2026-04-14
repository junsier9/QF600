from __future__ import annotations

import pandas as pd

from .paths import ProjectPaths, require_files


def load_raw_data(paths: ProjectPaths) -> dict[str, pd.DataFrame]:
    raw_files = {
        "crsp": paths.raw_dir / "CRSP.csv",
        "comp": paths.raw_dir / "Compustat.csv",
        "ccm": paths.raw_dir / "ccm.csv",
        "fama": paths.raw_dir / "fama.csv",
    }
    require_files(raw_files.values())
    return {name: pd.read_csv(path) for name, path in raw_files.items()}


def coerce_date_columns(*frames: pd.DataFrame) -> None:
    for frame in frames:
        for col in frame.columns:
            if "date" in col.lower():
                frame[col] = pd.to_datetime(frame[col], errors="coerce")


def build_merged_panel(
    crsp: pd.DataFrame,
    comp: pd.DataFrame,
    ccm: pd.DataFrame,
    fama: pd.DataFrame,
) -> pd.DataFrame:
    coerce_date_columns(crsp, comp, ccm, fama)

    crsp.columns = crsp.columns.str.upper()
    crsp = crsp[(crsp["SHRCD"].between(10, 11)) & (crsp["EXCHCD"].between(1, 3))]
    crsp = crsp[crsp["PRC"].abs() >= 1].copy()
    crsp["RET"] = pd.to_numeric(crsp["RET"], errors="coerce")

    comp.columns = comp.columns.str.upper()
    ccm.columns = ccm.columns.str.upper()
    fama.columns = fama.columns.str.upper()

    ccm["LINKDT"] = pd.to_datetime(ccm["LINKDT"], errors="coerce")
    ccm["LINKENDDT"] = pd.to_datetime(ccm["LINKENDDT"], errors="coerce")
    comp["DATADATE"] = pd.to_datetime(comp["DATADATE"], errors="coerce")

    merged_ccm = comp.merge(ccm[["GVKEY", "LPERMNO", "LINKDT", "LINKENDDT"]], on="GVKEY", how="left")
    merged_ccm = merged_ccm[
        (merged_ccm["DATADATE"] >= merged_ccm["LINKDT"])
        & ((merged_ccm["DATADATE"] <= merged_ccm["LINKENDDT"]) | merged_ccm["LINKENDDT"].isna())
    ].copy()
    merged_ccm["DATADATE_LAG"] = merged_ccm["DATADATE"] + pd.DateOffset(months=6)

    crsp = crsp.sort_values(["PERMNO", "DATE"])
    merged_ccm = merged_ccm.sort_values(["LPERMNO", "DATADATE_LAG"])
    merged_ccm["PERMNO"] = merged_ccm["LPERMNO"]

    crsp.columns = crsp.columns.str.upper()
    merged_ccm.columns = merged_ccm.columns.str.upper()

    for name, frame in {"crsp": crsp, "merged_ccm": merged_ccm}.items():
        frame["PERMNO"] = pd.to_numeric(frame["PERMNO"], errors="coerce")
        frame = frame.dropna(subset=["PERMNO"]).copy()
        frame["PERMNO"] = frame["PERMNO"].round().astype("int64")
        if name == "crsp":
            crsp = frame
        else:
            merged_ccm = frame

    crsp["DATE"] = pd.to_datetime(crsp["DATE"], errors="coerce").dt.tz_localize(None)
    merged_ccm["DATADATE_LAG"] = pd.to_datetime(merged_ccm["DATADATE_LAG"], errors="coerce").dt.tz_localize(None)
    crsp = crsp.dropna(subset=["DATE"]).copy()
    merged_ccm = merged_ccm.dropna(subset=["DATADATE_LAG"]).copy()

    crsp = crsp.sort_values(["PERMNO", "DATE"], kind="mergesort").reset_index(drop=True)
    merged_ccm = merged_ccm.sort_values(["PERMNO", "DATADATE_LAG"], kind="mergesort").reset_index(drop=True)

    candidate = crsp.merge(merged_ccm, on="PERMNO", how="left")
    candidate = candidate[candidate["DATADATE_LAG"] <= candidate["DATE"]].copy()
    candidate = candidate.sort_values(["PERMNO", "DATE", "DATADATE_LAG"])
    merged_alt = candidate.groupby(["PERMNO", "DATE"], as_index=False).tail(1)

    fama["DATEFF"] = pd.to_datetime(fama["DATEFF"], errors="coerce")
    merged = merged_alt.merge(fama, left_on="DATE", right_on="DATEFF", how="left")
    if "DATEFF" in merged.columns and (merged["DATE"] == merged["DATEFF"]).all():
        merged = merged.drop(columns=["DATEFF"])

    return merged

