from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _validate_day_bound(
    df: pd.DataFrame,
    day_col: str,
    table_name: str,
    landmark_day: float = 99.0,
) -> None:
    if day_col not in df.columns:
        raise ValueError(f"{table_name}: missing day column {day_col}")
    raw = df[day_col].dropna()
    if raw.empty:
        return
    vals = pd.to_numeric(raw, errors="coerce")
    if vals.isna().any():
        raise ValueError(f"{table_name}: day column {day_col} contains non-numeric values")
    arr = vals.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{table_name}: day column {day_col} contains non-finite values")
    if np.any(arr > landmark_day):
        bad = int(np.sum(arr > landmark_day))
        raise ValueError(
            f"{table_name}: {bad} row(s) exceed landmark day {landmark_day} in {day_col}"
        )


def _compute_ols_slope(days: np.ndarray, values: np.ndarray) -> float:
    mask = np.isfinite(days) & np.isfinite(values)
    t = days[mask]
    y = values[mask]
    if t.size < 2:
        return float("nan")
    t_centered = t - np.mean(t)
    denom = float(np.sum(t_centered * t_centered))
    if denom <= 1e-12:
        return float("nan")
    y_centered = y - np.mean(y)
    return float(np.sum(t_centered * y_centered) / denom)


def _base_frame(patient_ids: Sequence[str], id_col: str) -> pd.DataFrame:
    return pd.DataFrame({id_col: [str(pid) for pid in patient_ids]})


def _empty_process_frame(
    patient_ids: Sequence[str],
    id_col: str,
    prefix: str,
) -> Tuple[pd.DataFrame, List[str]]:
    base = _base_frame(patient_ids, id_col)
    proc_cols = [
        f"{prefix}_VISIT_COUNT",
        f"{prefix}_UNIQUE_DAYS",
        f"{prefix}_FIRST_DAY",
        f"{prefix}_LAST_DAY",
        f"{prefix}_DAYS_SINCE_LAST",
        f"{prefix}_HAS_DATA",
    ]
    base[f"{prefix}_VISIT_COUNT"] = 0.0
    base[f"{prefix}_UNIQUE_DAYS"] = 0.0
    base[f"{prefix}_FIRST_DAY"] = np.nan
    base[f"{prefix}_LAST_DAY"] = np.nan
    base[f"{prefix}_DAYS_SINCE_LAST"] = np.nan
    base[f"{prefix}_HAS_DATA"] = 0.0
    return base, proc_cols


def _aggregate_series(
    df: Optional[pd.DataFrame],
    id_col: str,
    day_col: str,
    value_cols: Sequence[str],
    patient_ids: Sequence[str],
    prefix: str,
    landmark_day: float = 99.0,
    same_day_agg: str = "mean",
    stats: Sequence[str] = ("first", "last", "mean", "min", "max", "delta", "slope"),
    extra_fn=None,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    base, proc_cols = _empty_process_frame(patient_ids, id_col, prefix)
    clinical_cols: List[str] = []
    for col in value_cols:
        for stat in stats:
            col_name = f"{prefix}_{col}_{stat}"
            base[col_name] = np.nan
            clinical_cols.append(col_name)

    if df is None or df.empty:
        return base, clinical_cols, proc_cols

    _validate_day_bound(df, day_col, prefix, landmark_day=landmark_day)
    if id_col not in df.columns:
        raise ValueError(f"{prefix}: missing ID column {id_col}")

    pid_str = [str(pid) for pid in patient_ids]
    pid_set = set(pid_str)
    work = df.copy()
    work[id_col] = work[id_col].astype(str)
    work = work[work[id_col].isin(pid_set)].copy()
    if work.empty:
        return base, clinical_cols, proc_cols

    work[day_col] = pd.to_numeric(work[day_col], errors="coerce")
    for col in value_cols:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            work[col] = np.nan

    raw_visit_counts = work.groupby(id_col).size().to_dict()

    work_days = work.dropna(subset=[day_col]).copy()
    if work_days.empty:
        for pid, cnt in raw_visit_counts.items():
            idx_mask = base[id_col] == pid
            base.loc[idx_mask, f"{prefix}_VISIT_COUNT"] = float(cnt)
            base.loc[idx_mask, f"{prefix}_HAS_DATA"] = 1.0
        return base, clinical_cols, proc_cols

    present_cols = list(value_cols)
    if same_day_agg == "median":
        collapsed = work_days.groupby([id_col, day_col], as_index=False)[present_cols].median()
    elif same_day_agg == "max":
        collapsed = work_days.groupby([id_col, day_col], as_index=False)[present_cols].max()
    else:
        collapsed = work_days.groupby([id_col, day_col], as_index=False)[present_cols].mean()

    collapsed = collapsed.sort_values([id_col, day_col], kind="mergesort").reset_index(drop=True)

    pid_to_row: Dict[str, int] = {pid: i for i, pid in enumerate(pid_str)}
    visit_arr = np.zeros(len(pid_str), dtype=np.float64)
    uniq_days_arr = np.zeros(len(pid_str), dtype=np.float64)
    first_day_arr = np.full(len(pid_str), np.nan, dtype=np.float64)
    last_day_arr = np.full(len(pid_str), np.nan, dtype=np.float64)
    days_since_arr = np.full(len(pid_str), np.nan, dtype=np.float64)
    has_data_arr = np.zeros(len(pid_str), dtype=np.float64)

    for pid, cnt in raw_visit_counts.items():
        r = pid_to_row[pid]
        visit_arr[r] = float(cnt)
        has_data_arr[r] = 1.0

    arrays: Dict[str, np.ndarray] = {
        col: np.full(len(pid_str), np.nan, dtype=np.float64) for col in clinical_cols
    }

    for pid, grp in collapsed.groupby(id_col, sort=False):
        r = pid_to_row[str(pid)]
        days = grp[day_col].to_numpy(dtype=np.float64)
        uniq_days_arr[r] = float(days.size)
        first_day_arr[r] = float(days[0])
        last_day_arr[r] = float(days[-1])
        days_since_arr[r] = float(landmark_day - days[-1])

        for col in present_cols:
            vals = grp[col].to_numpy(dtype=np.float64)
            finite_mask = np.isfinite(vals)
            if not np.any(finite_mask):
                continue
            fv = vals[finite_mask]
            fd = days[finite_mask]
            if "first" in stats:
                arrays[f"{prefix}_{col}_first"][r] = float(fv[0])
            if "last" in stats:
                arrays[f"{prefix}_{col}_last"][r] = float(fv[-1])
            if "mean" in stats:
                arrays[f"{prefix}_{col}_mean"][r] = float(np.mean(fv))
            if "median" in stats:
                arrays[f"{prefix}_{col}_median"][r] = float(np.median(fv))
            if "min" in stats:
                arrays[f"{prefix}_{col}_min"][r] = float(np.min(fv))
            if "max" in stats:
                arrays[f"{prefix}_{col}_max"][r] = float(np.max(fv))
            if "delta" in stats and fv.size >= 2:
                arrays[f"{prefix}_{col}_delta"][r] = float(fv[-1] - fv[0])
            if "range" in stats and fv.size >= 2:
                arrays[f"{prefix}_{col}_range"][r] = float(np.max(fv) - np.min(fv))
            if "slope" in stats:
                arrays[f"{prefix}_{col}_slope"][r] = _compute_ols_slope(fd, fv)

    base[f"{prefix}_VISIT_COUNT"] = visit_arr
    base[f"{prefix}_UNIQUE_DAYS"] = uniq_days_arr
    base[f"{prefix}_FIRST_DAY"] = first_day_arr
    base[f"{prefix}_LAST_DAY"] = last_day_arr
    base[f"{prefix}_DAYS_SINCE_LAST"] = days_since_arr
    base[f"{prefix}_HAS_DATA"] = has_data_arr
    for col_name in clinical_cols:
        base[col_name] = arrays[col_name]

    if extra_fn is not None:
        extra_cols = extra_fn(base, collapsed, pid_to_row, id_col, day_col)
        clinical_cols.extend(extra_cols)

    return base, clinical_cols, proc_cols


def extract_vs_features(
    vs_df: Optional[pd.DataFrame],
    patient_ids: Sequence[str],
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    work = None
    if vs_df is not None and not vs_df.empty:
        work = vs_df.copy()
        sbp = pd.to_numeric(work["SYSBP"], errors="coerce") if "SYSBP" in work.columns else np.nan
        dbp = pd.to_numeric(work["DIABP"], errors="coerce") if "DIABP" in work.columns else np.nan
        work["PULSE_PRESSURE"] = sbp - dbp
        if "WEIGHT" in work.columns and "HEIGHT" in work.columns:
            w = pd.to_numeric(work["WEIGHT"], errors="coerce")
            h = pd.to_numeric(work["HEIGHT"], errors="coerce")
            h_m = np.where(h > 0.0, h / 100.0, np.nan)
            work["BMI"] = w / (h_m * h_m)
        else:
            work["BMI"] = np.nan

    def _add_weight_rel(base, collapsed, pid_to_row, id_c, day_c):
        first_w = base["VS_WEIGHT_first"].to_numpy(dtype=np.float64)
        delta_w = base["VS_WEIGHT_delta"].to_numpy(dtype=np.float64)
        rel = np.full(len(base), np.nan, dtype=np.float64)
        valid = np.isfinite(delta_w) & np.isfinite(first_w) & (first_w > 0.0)
        rel[valid] = delta_w[valid] / first_w[valid]
        base["VS_WEIGHT_REL_CHANGE"] = rel
        return ["VS_WEIGHT_REL_CHANGE"]

    df_out, clin_cols, proc_cols = _aggregate_series(
        df=work,
        id_col=id_col,
        day_col="VSTESTDAY",
        value_cols=("HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT", "PULSE_PRESSURE", "BMI"),
        patient_ids=patient_ids,
        prefix="VS",
        landmark_day=landmark_day,
        same_day_agg="mean",
        stats=("first", "last", "mean", "min", "max", "delta", "slope"),
        extra_fn=_add_weight_rel,
    )
    if "VS_WEIGHT_REL_CHANGE" not in df_out.columns:
        df_out["VS_WEIGHT_REL_CHANGE"] = np.nan
        clin_cols.append("VS_WEIGHT_REL_CHANGE")
    return df_out, clin_cols, proc_cols


def extract_ecog_features(
    ecog_df: Optional[pd.DataFrame],
    patient_ids: Sequence[str],
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    def _add_ecog_extra(base, collapsed, pid_to_row, id_c, day_c):
        prop_ge2 = np.full(len(base), np.nan, dtype=np.float64)
        any_ge2 = np.full(len(base), np.nan, dtype=np.float64)
        for pid, grp in collapsed.groupby(id_c, sort=False):
            r = pid_to_row[str(pid)]
            vals = grp["ECOG"].to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                continue
            ge2 = finite >= 2.0
            prop_ge2[r] = float(np.mean(ge2))
            any_ge2[r] = float(np.any(ge2))
        base["ECOG_PROP_GE2"] = prop_ge2
        base["ECOG_ANY_GE2"] = any_ge2
        return ["ECOG_PROP_GE2", "ECOG_ANY_GE2"]

    df_out, clin_cols, proc_cols = _aggregate_series(
        df=ecog_df,
        id_col=id_col,
        day_col="ECOGDAY",
        value_cols=("ECOG",),
        patient_ids=patient_ids,
        prefix="ECOG",
        landmark_day=landmark_day,
        same_day_agg="max",
        stats=("first", "last", "max", "min", "mean", "delta", "slope"),
        extra_fn=_add_ecog_extra,
    )
    df_out["ECOG_worst"] = df_out["ECOG_ECOG_max"]
    df_out["ECOG_best"] = df_out["ECOG_ECOG_min"]
    clin_cols.extend(["ECOG_worst", "ECOG_best"])
    if "ECOG_PROP_GE2" not in df_out.columns:
        df_out["ECOG_PROP_GE2"] = np.nan
        df_out["ECOG_ANY_GE2"] = np.nan
        clin_cols.extend(["ECOG_PROP_GE2", "ECOG_ANY_GE2"])
    return df_out, clin_cols, proc_cols


def extract_ecg_features(
    ecg_df: Optional[pd.DataFrame],
    patient_ids: Sequence[str],
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    df_out, clin_cols, proc_cols = _aggregate_series(
        df=ecg_df,
        id_col=id_col,
        day_col="ECGDAY",
        value_cols=("QTCFTIME", "QTINTERV", "QRSINTERV", "PRINTERV", "RRINTERV", "EGHEARTRAT"),
        patient_ids=patient_ids,
        prefix="ECG",
        landmark_day=landmark_day,
        same_day_agg="median",
        stats=("median", "last", "delta", "range"),
    )

    cat_cols: List[str] = []
    for code in (1, 2, 3):
        df_out[f"ECG_QTINTERCAT_ANY_{code}"] = 0.0
        df_out[f"ECG_QTINTERCAT_LAST_{code}"] = 0.0
        cat_cols.extend([f"ECG_QTINTERCAT_ANY_{code}", f"ECG_QTINTERCAT_LAST_{code}"])

    if ecg_df is not None and not ecg_df.empty and "QTINTERCAT" in ecg_df.columns:
        pid_str = [str(pid) for pid in patient_ids]
        pid_set = set(pid_str)
        pid_to_row = {pid: i for i, pid in enumerate(pid_str)}
        work = ecg_df.loc[:, [id_col, "ECGDAY", "QTINTERCAT"]].copy()
        work[id_col] = work[id_col].astype(str)
        work = work[work[id_col].isin(pid_set)].copy()
        work["ECGDAY"] = pd.to_numeric(work["ECGDAY"], errors="coerce")
        work["QTINTERCAT"] = pd.to_numeric(work["QTINTERCAT"], errors="coerce")
        work = work.dropna(subset=["ECGDAY", "QTINTERCAT"])
        if not work.empty:
            collapsed_cat = work.groupby([id_col, "ECGDAY"], as_index=False)["QTINTERCAT"].max()
            collapsed_cat = collapsed_cat.sort_values([id_col, "ECGDAY"], kind="mergesort")
            any_arrays = {c: np.zeros(len(pid_str), dtype=np.float64) for c in (1, 2, 3)}
            last_arrays = {c: np.zeros(len(pid_str), dtype=np.float64) for c in (1, 2, 3)}
            for pid, grp in collapsed_cat.groupby(id_col, sort=False):
                r = pid_to_row[str(pid)]
                vals = grp["QTINTERCAT"].to_numpy(dtype=np.float64)
                for code in (1, 2, 3):
                    if np.any(vals == float(code)):
                        any_arrays[code][r] = 1.0
                if vals[-1] in (1.0, 2.0, 3.0):
                    last_arrays[int(vals[-1])][r] = 1.0
            for code in (1, 2, 3):
                df_out[f"ECG_QTINTERCAT_ANY_{code}"] = any_arrays[code]
                df_out[f"ECG_QTINTERCAT_LAST_{code}"] = last_arrays[code]

    clin_cols.extend(cat_cols)
    return df_out, clin_cols, proc_cols


def extract_qs_features(
    qs1_df: Optional[pd.DataFrame],
    qs2_df: Optional[pd.DataFrame],
    patient_ids: Sequence[str],
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    df1, clin1, proc1 = _aggregate_series(
        df=qs1_df,
        id_col=id_col,
        day_col="QSDAY",
        value_cols=("SCORE1", "SCORE2", "SCORE3"),
        patient_ids=patient_ids,
        prefix="QS1",
        landmark_day=landmark_day,
        same_day_agg="mean",
        stats=("first", "last", "mean", "delta", "slope"),
    )
    df2, clin2, proc2 = _aggregate_series(
        df=qs2_df,
        id_col=id_col,
        day_col="QSDAY",
        value_cols=("SCORE4", "SCORE5"),
        patient_ids=patient_ids,
        prefix="QS2",
        landmark_day=landmark_day,
        same_day_agg="mean",
        stats=("first", "last", "mean", "delta", "slope"),
    )
    merged = df1.merge(df2, on=id_col, how="left")
    return merged, clin1 + clin2, proc1 + proc2
