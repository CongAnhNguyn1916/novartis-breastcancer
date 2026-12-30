from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from src.data.external import read_xlsx_sheet_stdlib


def load_who_air_quality_windows(
    xlsx_path: Union[str, Path],
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    raw = read_xlsx_sheet_stdlib(xlsx_path, max_rows=max_rows)
    if raw.empty:
        return pd.DataFrame(
            columns=["REGION_ID", "MEAS_START_DATE", "MEAS_END_DATE", "PM25", "PM10", "NO2", "ISO3", "CITY", "YEAR"]
        )
    df = raw.dropna(subset=["city", "year"]).copy()
    years = pd.to_numeric(df["year"], errors="coerce")
    valid_y = years.notna()
    df = df.loc[valid_y].copy()
    years_i = years.loc[valid_y].astype(int)

    iso_col = df["iso3"].astype(str).str.strip() if "iso3" in df.columns else "UNK"
    city_col = df["city"].astype(str).str.strip()
    out = pd.DataFrame(
        {
            "REGION_ID": iso_col + "::" + city_col,
            "ISO3": iso_col,
            "CITY": city_col,
            "YEAR": years_i,
            "MEAS_START_DATE": years_i.astype(np.float64),
            "MEAS_END_DATE": (years_i + 1).astype(np.float64),
            "PM25": pd.to_numeric(df["pm25_concentration"], errors="coerce")
            if "pm25_concentration" in df.columns
            else np.nan,
            "PM10": pd.to_numeric(df["pm10_concentration"], errors="coerce")
            if "pm10_concentration" in df.columns
            else np.nan,
            "NO2": pd.to_numeric(df["no2_concentration"], errors="coerce")
            if "no2_concentration" in df.columns
            else np.nan,
        }
    )
    out = out.groupby(
        ["REGION_ID", "MEAS_START_DATE", "MEAS_END_DATE", "ISO3", "CITY", "YEAR"],
        as_index=False,
    )[["PM25", "PM10", "NO2"]].mean()
    return out


def link_environmental_exposure(
    patient_periods_df: pd.DataFrame,
    exposure_df: pd.DataFrame,
    id_col: str = "USUBJID",
    region_col: str = "REGION_ID",
    start_col: str = "START_DATE",
    end_col: str = "END_DATE",
    landmark_col: str = "LANDMARK_DATE",
    value_cols: Sequence[str] = ("PM25",),
    exposure_start_col: Optional[str] = None,
    exposure_end_col: Optional[str] = None,
) -> Dict[str, Any]:
    exp_start = exposure_start_col or (
        "MEAS_START_DATE" if "MEAS_START_DATE" in exposure_df.columns else start_col
    )
    exp_end = exposure_end_col or (
        "MEAS_END_DATE" if "MEAS_END_DATE" in exposure_df.columns else end_col
    )

    req_patient = {id_col, region_col, start_col, end_col, landmark_col}
    req_exposure = {region_col, exp_start, exp_end} | set(value_cols)
    missing_p = sorted(req_patient - set(patient_periods_df.columns))
    missing_e = sorted(req_exposure - set(exposure_df.columns))
    if missing_p or missing_e:
        errors: List[str] = []
        if missing_p:
            errors.append(f"patient_periods_df missing required linkage columns: {missing_p}")
        if missing_e:
            errors.append(f"exposure_df missing required columns: {missing_e}")
        return {"status": "unavailable", "df": None, "errors": errors}

    p_df = patient_periods_df.copy()
    p_df[start_col] = pd.to_numeric(p_df[start_col], errors="coerce")
    p_df[end_col] = pd.to_numeric(p_df[end_col], errors="coerce")
    p_df[landmark_col] = pd.to_numeric(p_df[landmark_col], errors="coerce")

    if np.any(p_df[end_col].to_numpy(dtype=np.float64) <= p_df[start_col].to_numpy(dtype=np.float64)):
        return {
            "status": "invalid_period",
            "df": None,
            "errors": ["period end date must be strictly after start date"],
        }
    if np.any(p_df[end_col].to_numpy(dtype=np.float64) > p_df[landmark_col].to_numpy(dtype=np.float64)):
        return {
            "status": "blocked_future_leakage",
            "df": None,
            "errors": ["residence period end date exceeds patient landmark date"],
        }

    e_df = exposure_df.copy()
    e_df[exp_start] = pd.to_numeric(e_df[exp_start], errors="coerce")
    e_df[exp_end] = pd.to_numeric(e_df[exp_end], errors="coerce")

    exp_rename = {exp_start: "_EXP_START", exp_end: "_EXP_END"}
    e_work = e_df.rename(columns=exp_rename)
    merged = p_df.merge(e_work, on=region_col, how="left")

    res_s = merged[start_col].to_numpy(dtype=np.float64)
    res_e = merged[end_col].to_numpy(dtype=np.float64)
    m_s = merged["_EXP_START"].to_numpy(dtype=np.float64)
    m_e = merged["_EXP_END"].to_numpy(dtype=np.float64)
    lm = merged[landmark_col].to_numpy(dtype=np.float64)

    has_window = np.isfinite(m_s) & np.isfinite(m_e)
    overlap = np.zeros(len(merged), dtype=np.float64)
    overlap[has_window] = np.maximum(
        0.0,
        np.minimum(res_e[has_window], m_e[has_window])
        - np.maximum(res_s[has_window], m_s[has_window]),
    )
    if np.any((overlap > 0.0) & (m_e > lm)):
        return {
            "status": "blocked_future_leakage",
            "df": None,
            "errors": ["matched exposure window end date exceeds patient landmark date"],
        }
    merged["_OVERLAP_DAYS"] = overlap

    total_days_by_id = (
        p_df.assign(_D=(p_df[end_col] - p_df[start_col]).astype(np.float64))
        .groupby(id_col, sort=True)["_D"]
        .sum()
        .to_dict()
    )

    rows: List[Dict[str, Any]] = []
    for pid, grp in merged.groupby(id_col, sort=True):
        total_days = float(total_days_by_id.get(pid, 0.0))
        entry: Dict[str, Any] = {id_col: pid, "ENV_TOTAL_DAYS": total_days}
        ov = grp["_OVERLAP_DAYS"].to_numpy(dtype=np.float64)
        for vcol in value_cols:
            vals = pd.to_numeric(grp[vcol], errors="coerce").to_numpy(dtype=np.float64)
            valid = (ov > 0.0) & np.isfinite(vals)
            covered_days = float(np.sum(ov[valid]))
            entry[f"ENV_{vcol}_COVERAGE"] = (
                min(1.0, covered_days / total_days) if total_days > 0.0 else 0.0
            )
            if covered_days > 0.0:
                entry[f"ENV_{vcol}_WEIGHTED_MEAN"] = float(
                    np.sum(ov[valid] * vals[valid]) / covered_days
                )
            else:
                entry[f"ENV_{vcol}_WEIGHTED_MEAN"] = float("nan")
        rows.append(entry)

    return {"status": "ok", "df": pd.DataFrame(rows), "errors": []}
