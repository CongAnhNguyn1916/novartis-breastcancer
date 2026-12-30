from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd


def link_environmental_exposure(
    patient_periods_df: pd.DataFrame,
    exposure_df: pd.DataFrame,
    id_col: str = "USUBJID",
    region_col: str = "REGION_ID",
    start_col: str = "START_DATE",
    end_col: str = "END_DATE",
    landmark_col: str = "LANDMARK_DATE",
    value_cols: Sequence[str] = ("PM25",),
) -> Dict[str, Any]:
    req_patient = {id_col, region_col, start_col, end_col, landmark_col}
    req_exposure = {region_col, start_col, end_col} | set(value_cols)
    missing_p = sorted(req_patient - set(patient_periods_df.columns))
    missing_e = sorted(req_exposure - set(exposure_df.columns))
    if missing_p or missing_e:
        errors: List[str] = []
        if missing_p:
            errors.append(f"patient_periods_df missing required linkage columns: {missing_p}")
        if missing_e:
            errors.append(f"exposure_df missing required columns: {missing_e}")
        return {"status": "unavailable", "df": None, "errors": errors}

    merged = patient_periods_df.merge(
        exposure_df,
        on=[region_col, start_col, end_col],
        how="left",
        validate="many_to_one",
    )
    if np.any(merged[end_col].to_numpy(dtype=np.float64) > merged[landmark_col].to_numpy(dtype=np.float64)):
        return {
            "status": "blocked_future_leakage",
            "df": None,
            "errors": ["exposure period end date exceeds patient landmark date"],
        }

    durations = (
        merged[end_col].to_numpy(dtype=np.float64)
        - merged[start_col].to_numpy(dtype=np.float64)
    )
    if np.any(durations <= 0.0):
        return {
            "status": "invalid_period",
            "df": None,
            "errors": ["period end date must be strictly after start date"],
        }
    merged["_DUR_DAYS"] = durations

    rows: List[Dict[str, Any]] = []
    for pid, grp in merged.groupby(id_col, sort=True):
        total_days = float(grp["_DUR_DAYS"].sum())
        entry: Dict[str, Any] = {id_col: pid, "ENV_TOTAL_DAYS": total_days}
        for vcol in value_cols:
            vals = pd.to_numeric(grp[vcol], errors="coerce").to_numpy(dtype=np.float64)
            durs = grp["_DUR_DAYS"].to_numpy(dtype=np.float64)
            valid = np.isfinite(vals)
            covered_days = float(np.sum(durs[valid]))
            entry[f"ENV_{vcol}_COVERAGE"] = covered_days / total_days if total_days > 0 else 0.0
            if covered_days > 0.0:
                entry[f"ENV_{vcol}_WEIGHTED_MEAN"] = float(
                    np.sum(durs[valid] * vals[valid]) / covered_days
                )
            else:
                entry[f"ENV_{vcol}_WEIGHTED_MEAN"] = float("nan")
        rows.append(entry)

    return {"status": "ok", "df": pd.DataFrame(rows), "errors": []}
