from typing import List

import numpy as np
import pandas as pd


COMPACT_CORE_COLS = (
    "MENOSTAT",
    "AGEGROUP",
    "STAGEINIT",
    "STAGEINITDAY",
    "STAGEBSL",
    "META",
    "LOC",
    "METALOC1",
    "METALOC2",
    "METALOC3",
    "METALOC4",
    "METALOC5",
    "METALOC6",
    "RECSTATUS1",
    "RECSTATUS2",
    "RECSTATUS3",
    "HISTGRAD",
    "THERAPY1",
    "THERAPY2",
    "THERAPY3",
    "THERAPY4",
    "THERAPY5",
    "ECOG_ECOG_first",
    "ECOG_ECOG_last",
    "ECOG_ECOG_max",
    "ECOG_ECOG_delta",
    "PRIORMED_COUNT",
    "PRIORMED_DAYS_TO_LANDMARK",
    "PRIORMED_DUR_SUM",
    "PRIORMED_PTMEDSET_CNT_1",
    "PRIORMED_PTMEDSET_CNT_2",
    "PRIORMED_PTMEDSET_CNT_3",
    "PRIORRAD_COUNT",
    "PRIORSUR_COUNT",
    "PRIORSUR_DAYS_TO_LANDMARK",
)

PLUS_ONCOLOGY_EXTRA_COLS = (
    "PRIORMED_LAST_START_DAY",
    "PRIORMED_LAST_END_DAY",
    "PRIORMED_N_UNIQUE_MED",
    "PRIORMED_PTMEDREAS_CNT_1",
    "PRIORMED_PTMEDREAS_CNT_2",
    "PRIORRAD_LAST_END_DAY",
    "PRIORRAD_DAYS_TO_LANDMARK",
    "PRIORRAD_DUR_SUM",
    "PRIORSUR_LAST_DAY",
    "CMCOUNT",
    "MHCOUNT",
    "SAECOUNT",
    "CTCCOUNT",
    "AEACNRIB",
    "VS_PULSE_PRESSURE_mean",
    "VS_SYSBP_mean",
    "VS_WEIGHT_rel_change",
    "QS1_SCORE2_first",
    "QS2_SCORE5_first",
    "QS1_SCORE1_delta",
    "QS2_SCORE4_delta",
    "ECG_RRINTERV_median",
    "ECG_QTCFTIME_max",
)

V1_EXCLUDED_MAIN_PREFIXES = (
    "SAESOC_",
    "SAEHLG_",
    "CTCSOC_",
    "CTCHLG_",
    "VS_",
    "ECG_",
    "QS1_",
    "QS2_",
    "QS_",
)

V1_EXCLUDED_MAIN_COLS = frozenset({"SAECOUNT", "CTCCOUNT", "AEACNRIB"})


def _num_col(X: pd.DataFrame, col: str) -> pd.Series:
    if col in X.columns:
        return pd.to_numeric(X[col], errors="coerce")
    return pd.Series(np.nan, index=X.index, dtype=np.float64)


def extract_v1_full_view(X: pd.DataFrame) -> pd.DataFrame:
    kept: List[str] = [
        c
        for c in X.columns
        if c not in V1_EXCLUDED_MAIN_COLS
        and not c.startswith(V1_EXCLUDED_MAIN_PREFIXES)
    ]
    if not kept:
        return X.copy()
    return X.loc[:, kept].copy()


def engineer_compact_features(X: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=X.index)
    init_days = (-_num_col(X, "STAGEINITDAY")).clip(lower=0.0)
    out["fe_dfi_log"] = np.log1p(init_days)
    out["fe_denovo"] = (init_days <= 90.0).astype(np.float64).where(init_days.notna())
    metaloc_sum = pd.Series(0.0, index=X.index, dtype=np.float64)
    for idx in range(1, 7):
        metaloc_sum = metaloc_sum + _num_col(X, f"METALOC{idx}").fillna(0.0)
    out["fe_n_metaloc"] = metaloc_sum
    out["fe_prior_recency"] = np.log1p(_num_col(X, "PRIORMED_DAYS_TO_LANDMARK").clip(lower=0.0))
    out["fe_prior_dur_log"] = np.log1p(_num_col(X, "PRIORMED_DUR_SUM").clip(lower=0.0))
    out["fe_any_priormed"] = (_num_col(X, "PRIORMED_COUNT").fillna(0.0) > 0.0).astype(np.float64)
    ecog_delta = _num_col(X, "ECOG_ECOG_delta")
    out["fe_ecog_up"] = (ecog_delta > 0.0).astype(np.float64).where(ecog_delta.notna(), 0.0)
    return out


def engineer_plus_oncology_features(X: pd.DataFrame) -> pd.DataFrame:
    out = engineer_compact_features(X)
    therapy_sum = pd.Series(0.0, index=X.index, dtype=np.float64)
    for idx in range(1, 6):
        therapy_sum = therapy_sum + _num_col(X, f"THERAPY{idx}").fillna(0.0)
    out["fe_therapy_total"] = therapy_sum
    out["fe_therapy_combo"] = (therapy_sum >= 2.0).astype(np.float64)
    out["fe_visceral_x_ecog"] = _num_col(X, "METALOC4").fillna(0.0) * (
        _num_col(X, "ECOG_ECOG_max").fillna(0.0) + 1.0
    )
    out["fe_rad_recency"] = np.log1p(_num_col(X, "PRIORRAD_DAYS_TO_LANDMARK").clip(lower=0.0))
    out["fe_sae_any"] = (_num_col(X, "SAECOUNT").fillna(0.0) > 0.0).astype(np.float64)

    r1 = _num_col(X, "RECSTATUS1")
    r2 = _num_col(X, "RECSTATUS2")
    r3 = _num_col(X, "RECSTATUS3")
    any_rec_known = r1.notna() | r2.notna() | r3.notna()
    out["fe_hr_pos"] = ((r2 == 1.0) | (r3 == 1.0)).astype(np.float64).where(any_rec_known)
    all_rec_known = r1.notna() & r2.notna() & r3.notna()
    out["fe_tnbc_like"] = (
        ((r1 == 0.0) & (r2 == 0.0) & (r3 == 0.0)).astype(np.float64).where(all_rec_known)
    )
    out["fe_stage_jump"] = (_num_col(X, "STAGEBSL") - _num_col(X, "STAGEINIT")).clip(lower=0.0)
    out["fe_med_gap_from_init"] = (
        _num_col(X, "PRIORMED_LAST_END_DAY") - _num_col(X, "STAGEINITDAY")
    ).clip(lower=0.0)
    return out


def build_compact_view(X: pd.DataFrame) -> pd.DataFrame:
    base = pd.DataFrame({col: _num_col(X, col) for col in COMPACT_CORE_COLS}, index=X.index)
    return pd.concat([base, engineer_compact_features(X)], axis=1)


def build_plus_oncology_view(X: pd.DataFrame) -> pd.DataFrame:
    ordered_cols = list(COMPACT_CORE_COLS) + [
        c for c in PLUS_ONCOLOGY_EXTRA_COLS if c not in COMPACT_CORE_COLS
    ]
    base = pd.DataFrame({col: _num_col(X, col) for col in ordered_cols}, index=X.index)
    return pd.concat([base, engineer_plus_oncology_features(X)], axis=1)
