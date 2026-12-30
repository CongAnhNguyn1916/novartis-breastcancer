from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.contracts import validate_merged_table
from src.features.longitudinal import _base_frame, _validate_day_bound


PRIOR_MED_CODES: Dict[str, Tuple[int, ...]] = {
    "PTMEDNAM": (1, 2, 3, 4, 5),
    "PTMEDSET": (1, 2, 3),
    "PTMEDBRESP": (1, 2, 3, 4),
    "PTMEDREAS": (1, 2),
}

PRIOR_RAD_CODES: Dict[str, Tuple[int, ...]] = {
    "RADIOSET": (1, 2, 3),
    "RADIOLOC": (1, 2, 3, 4, 6),
}

PRIOR_SUR_CODES: Dict[str, Tuple[int, ...]] = {
    "SURGERYRESIDIS": (0, 1, 98, 99),
}


def _add_categorical_counts(
    out_df: pd.DataFrame,
    work_df: Optional[pd.DataFrame],
    pid_to_row: Dict[str, int],
    id_col: str,
    prefix: str,
    code_map: Mapping[str, Sequence[int]],
) -> List[str]:
    created_cols: List[str] = []
    n_rows = len(out_df)
    for col, known_codes in code_map.items():
        known_set = {int(c) for c in known_codes}
        col_arrays: Dict[str, np.ndarray] = {
            f"{prefix}_{col}_CNT_{int(c)}": np.zeros(n_rows, dtype=np.float64)
            for c in known_codes
        }
        other_name = f"{prefix}_{col}_CNT_OTHER"
        col_arrays[other_name] = np.zeros(n_rows, dtype=np.float64)

        if work_df is not None and not work_df.empty and col in work_df.columns:
            vals = pd.to_numeric(work_df[col], errors="coerce")
            ids = work_df[id_col].astype(str).tolist()
            for pid, val in zip(ids, vals.tolist()):
                if pid not in pid_to_row or val is None or not np.isfinite(val):
                    continue
                r = pid_to_row[pid]
                if float(val).is_integer() and int(val) in known_set:
                    col_arrays[f"{prefix}_{col}_CNT_{int(val)}"][r] += 1.0
                else:
                    col_arrays[other_name][r] += 1.0

        for name, arr in col_arrays.items():
            out_df[name] = arr
            created_cols.append(name)
    return created_cols


def _compute_duration_stats(
    out_df: pd.DataFrame,
    work_df: Optional[pd.DataFrame],
    pid_to_row: Dict[str, int],
    id_col: str,
    start_col: str,
    end_col: str,
    prefix: str,
) -> Tuple[List[str], List[str]]:
    n_rows = len(out_df)
    dur_mean = np.full(n_rows, np.nan, dtype=np.float64)
    dur_max = np.full(n_rows, np.nan, dtype=np.float64)
    dur_sum = np.full(n_rows, np.nan, dtype=np.float64)
    inv_cnt = np.zeros(n_rows, dtype=np.float64)

    if work_df is not None and not work_df.empty and start_col in work_df.columns and end_col in work_df.columns:
        starts = pd.to_numeric(work_df[start_col], errors="coerce").to_numpy(dtype=np.float64)
        ends = pd.to_numeric(work_df[end_col], errors="coerce").to_numpy(dtype=np.float64)
        ids = work_df[id_col].astype(str).tolist()
        valid_by_row: Dict[int, List[float]] = {}
        for pid, st, en in zip(ids, starts, ends):
            if pid not in pid_to_row:
                continue
            r = pid_to_row[pid]
            if not (np.isfinite(st) and np.isfinite(en)):
                continue
            if en < st:
                inv_cnt[r] += 1.0
                continue
            valid_by_row.setdefault(r, []).append(float(en - st))
        for r, durs in valid_by_row.items():
            arr = np.asarray(durs, dtype=np.float64)
            dur_mean[r] = float(np.mean(arr))
            dur_max[r] = float(np.max(arr))
            dur_sum[r] = float(np.sum(arr))

    out_df[f"{prefix}_DUR_MEAN"] = dur_mean
    out_df[f"{prefix}_DUR_MAX"] = dur_max
    out_df[f"{prefix}_DUR_SUM"] = dur_sum
    out_df[f"{prefix}_INVALID_DUR_COUNT"] = inv_cnt
    clin = [f"{prefix}_DUR_MEAN", f"{prefix}_DUR_MAX", f"{prefix}_DUR_SUM"]
    proc = [f"{prefix}_INVALID_DUR_COUNT"]
    return clin, proc


def extract_prior_med_features(
    med_df: Optional[pd.DataFrame],
    patient_ids: Sequence[str],
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    pid_str = [str(pid) for pid in patient_ids]
    pid_set = set(pid_str)
    pid_to_row = {pid: i for i, pid in enumerate(pid_str)}
    out_df = _base_frame(pid_str, id_col)
    n_rows = len(pid_str)

    count_arr = np.zeros(n_rows, dtype=np.float64)
    uniq_med_arr = np.zeros(n_rows, dtype=np.float64)
    last_start_arr = np.full(n_rows, np.nan, dtype=np.float64)
    last_end_arr = np.full(n_rows, np.nan, dtype=np.float64)
    days_to_lm_arr = np.full(n_rows, np.nan, dtype=np.float64)

    work = None
    if med_df is not None and not med_df.empty:
        _validate_day_bound(med_df, "PTMEDSTARTDAY", "PriorMED", landmark_day=landmark_day)
        _validate_day_bound(med_df, "PTMEDENDDAY", "PriorMED", landmark_day=landmark_day)
        work = med_df.copy()
        work[id_col] = work[id_col].astype(str)
        work = work[work[id_col].isin(pid_set)].copy()
        if not work.empty:
            work["PTMEDSTARTDAY"] = pd.to_numeric(work["PTMEDSTARTDAY"], errors="coerce")
            work["PTMEDENDDAY"] = pd.to_numeric(work["PTMEDENDDAY"], errors="coerce")
            for pid, grp in work.groupby(id_col, sort=False):
                r = pid_to_row[str(pid)]
                count_arr[r] = float(len(grp))
                if "PTMEDNAM" in grp.columns:
                    uniq_med_arr[r] = float(grp["PTMEDNAM"].dropna().nunique())
                st_vals = grp["PTMEDSTARTDAY"].dropna().to_numpy(dtype=np.float64)
                en_vals = grp["PTMEDENDDAY"].dropna().to_numpy(dtype=np.float64)
                if st_vals.size > 0:
                    last_start_arr[r] = float(np.max(st_vals))
                if en_vals.size > 0:
                    last_end_arr[r] = float(np.max(en_vals))
                    days_to_lm_arr[r] = float(landmark_day - last_end_arr[r])
                elif st_vals.size > 0:
                    days_to_lm_arr[r] = float(landmark_day - last_start_arr[r])

    out_df["PRIORMED_COUNT"] = count_arr
    out_df["PRIORMED_N_UNIQUE_MED"] = uniq_med_arr
    out_df["PRIORMED_LAST_START_DAY"] = last_start_arr
    out_df["PRIORMED_LAST_END_DAY"] = last_end_arr
    out_df["PRIORMED_DAYS_TO_LANDMARK"] = days_to_lm_arr

    clin_cols = [
        "PRIORMED_COUNT",
        "PRIORMED_N_UNIQUE_MED",
        "PRIORMED_LAST_START_DAY",
        "PRIORMED_LAST_END_DAY",
        "PRIORMED_DAYS_TO_LANDMARK",
    ]
    dur_clin, dur_proc = _compute_duration_stats(
        out_df, work, pid_to_row, id_col, "PTMEDSTARTDAY", "PTMEDENDDAY", "PRIORMED"
    )
    clin_cols.extend(dur_clin)
    cat_cols = _add_categorical_counts(
        out_df, work, pid_to_row, id_col, "PRIORMED", PRIOR_MED_CODES
    )
    clin_cols.extend(cat_cols)
    return out_df, clin_cols, dur_proc


def extract_prior_rad_features(
    rad_df: Optional[pd.DataFrame],
    patient_ids: Sequence[str],
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    pid_str = [str(pid) for pid in patient_ids]
    pid_set = set(pid_str)
    pid_to_row = {pid: i for i, pid in enumerate(pid_str)}
    out_df = _base_frame(pid_str, id_col)
    n_rows = len(pid_str)

    count_arr = np.zeros(n_rows, dtype=np.float64)
    uniq_loc_arr = np.zeros(n_rows, dtype=np.float64)
    last_end_arr = np.full(n_rows, np.nan, dtype=np.float64)
    days_to_lm_arr = np.full(n_rows, np.nan, dtype=np.float64)

    work = None
    if rad_df is not None and not rad_df.empty:
        _validate_day_bound(rad_df, "RADIOSTARTDAY", "PriorRAD", landmark_day=landmark_day)
        _validate_day_bound(rad_df, "RADIOENDDAY", "PriorRAD", landmark_day=landmark_day)
        work = rad_df.copy()
        work[id_col] = work[id_col].astype(str)
        work = work[work[id_col].isin(pid_set)].copy()
        if not work.empty:
            work["RADIOSTARTDAY"] = pd.to_numeric(work["RADIOSTARTDAY"], errors="coerce")
            work["RADIOENDDAY"] = pd.to_numeric(work["RADIOENDDAY"], errors="coerce")
            for pid, grp in work.groupby(id_col, sort=False):
                r = pid_to_row[str(pid)]
                count_arr[r] = float(len(grp))
                if "RADIOLOC" in grp.columns:
                    uniq_loc_arr[r] = float(grp["RADIOLOC"].dropna().nunique())
                en_vals = grp["RADIOENDDAY"].dropna().to_numpy(dtype=np.float64)
                st_vals = grp["RADIOSTARTDAY"].dropna().to_numpy(dtype=np.float64)
                if en_vals.size > 0:
                    last_end_arr[r] = float(np.max(en_vals))
                    days_to_lm_arr[r] = float(landmark_day - last_end_arr[r])
                elif st_vals.size > 0:
                    days_to_lm_arr[r] = float(landmark_day - float(np.max(st_vals)))

    out_df["PRIORRAD_COUNT"] = count_arr
    out_df["PRIORRAD_N_UNIQUE_LOC"] = uniq_loc_arr
    out_df["PRIORRAD_LAST_END_DAY"] = last_end_arr
    out_df["PRIORRAD_DAYS_TO_LANDMARK"] = days_to_lm_arr

    clin_cols = [
        "PRIORRAD_COUNT",
        "PRIORRAD_N_UNIQUE_LOC",
        "PRIORRAD_LAST_END_DAY",
        "PRIORRAD_DAYS_TO_LANDMARK",
    ]
    dur_clin, dur_proc = _compute_duration_stats(
        out_df, work, pid_to_row, id_col, "RADIOSTARTDAY", "RADIOENDDAY", "PRIORRAD"
    )
    clin_cols.extend(dur_clin)
    cat_cols = _add_categorical_counts(
        out_df, work, pid_to_row, id_col, "PRIORRAD", PRIOR_RAD_CODES
    )
    clin_cols.extend(cat_cols)
    return out_df, clin_cols, dur_proc


def extract_prior_sur_features(
    sur_df: Optional[pd.DataFrame],
    patient_ids: Sequence[str],
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    pid_str = [str(pid) for pid in patient_ids]
    pid_set = set(pid_str)
    pid_to_row = {pid: i for i, pid in enumerate(pid_str)}
    out_df = _base_frame(pid_str, id_col)
    n_rows = len(pid_str)

    count_arr = np.zeros(n_rows, dtype=np.float64)
    last_day_arr = np.full(n_rows, np.nan, dtype=np.float64)
    days_to_lm_arr = np.full(n_rows, np.nan, dtype=np.float64)

    work = None
    if sur_df is not None and not sur_df.empty:
        _validate_day_bound(sur_df, "SURGERYDAY", "PriorSUR", landmark_day=landmark_day)
        work = sur_df.copy()
        work[id_col] = work[id_col].astype(str)
        work = work[work[id_col].isin(pid_set)].copy()
        if not work.empty:
            work["SURGERYDAY"] = pd.to_numeric(work["SURGERYDAY"], errors="coerce")
            for pid, grp in work.groupby(id_col, sort=False):
                r = pid_to_row[str(pid)]
                count_arr[r] = float(len(grp))
                d_vals = grp["SURGERYDAY"].dropna().to_numpy(dtype=np.float64)
                if d_vals.size > 0:
                    last_day_arr[r] = float(np.max(d_vals))
                    days_to_lm_arr[r] = float(landmark_day - last_day_arr[r])

    out_df["PRIORSUR_COUNT"] = count_arr
    out_df["PRIORSUR_LAST_DAY"] = last_day_arr
    out_df["PRIORSUR_DAYS_TO_LANDMARK"] = days_to_lm_arr

    clin_cols = [
        "PRIORSUR_COUNT",
        "PRIORSUR_LAST_DAY",
        "PRIORSUR_DAYS_TO_LANDMARK",
    ]
    cat_cols = _add_categorical_counts(
        out_df, work, pid_to_row, id_col, "PRIORSUR", PRIOR_SUR_CODES
    )
    clin_cols.extend(cat_cols)
    return out_df, clin_cols, []


def extract_prior_therapy_features(
    med_df: Optional[pd.DataFrame],
    rad_df: Optional[pd.DataFrame],
    sur_df: Optional[pd.DataFrame],
    patient_ids: Sequence[str],
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    df_med, c_med, p_med = extract_prior_med_features(med_df, patient_ids, id_col, landmark_day)
    df_rad, c_rad, p_rad = extract_prior_rad_features(rad_df, patient_ids, id_col, landmark_day)
    df_sur, c_sur, p_sur = extract_prior_sur_features(sur_df, patient_ids, id_col, landmark_day)

    merged = df_med.merge(df_rad, on=id_col, how="left")
    rep1 = validate_merged_table(df_med, merged, id_col=id_col)
    if not rep1.is_valid:
        raise ValueError("; ".join(rep1.errors))
    merged2 = merged.merge(df_sur, on=id_col, how="left")
    rep2 = validate_merged_table(merged, merged2, id_col=id_col)
    if not rep2.is_valid:
        raise ValueError("; ".join(rep2.errors))

    return merged2, c_med + c_rad + c_sur, p_med + p_rad + p_sur
