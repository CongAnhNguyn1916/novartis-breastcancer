from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.data.contracts import AUX_TABLES, validate_merged_table
from src.features.interactions import build_clinical_interactions
from src.features.longitudinal import (
    extract_ecg_features,
    extract_ecog_features,
    extract_qs_features,
    extract_vs_features,
)
from src.features.prior_therapy import extract_prior_therapy_features
from src.features.schema import load_feature_schema


SUPPORTED_V2_BLOCKS = ("main", "vs", "ecog", "ecg", "qs", "prior")


def _aggregate_aux_table(path: Path, id_col: str) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if id_col not in df.columns or df.empty:
        return None
    prefix = path.stem.upper()
    counts = df.groupby(id_col).size().rename(f"{prefix}_ROW_COUNT").to_frame()
    numeric_cols = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col != id_col
    ]
    if not numeric_cols:
        return counts.reset_index()

    agg = df.groupby(id_col)[numeric_cols].agg(["mean", "min", "max", "last"])
    agg.columns = [f"{prefix}_{col}_{stat}" for col, stat in agg.columns]
    merged = counts.join(agg, how="left").reset_index()
    return merged


def build_feature_matrix(
    main_df: pd.DataFrame,
    aux_dir: Optional[Union[str, Path]] = None,
    id_col: str = "USUBJID",
    drop_cols: Sequence[str] = ("PROGRESS", "PROGRESSDAY", "STUDYTYPE"),
    feature_mode: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    if feature_mode is not None and feature_mode not in ("main", "main_plus_aux"):
        raise ValueError(f"unsupported feature_mode: {feature_mode}")

    if feature_mode == "main_plus_aux":
        use_aux = aux_dir is not None
    elif feature_mode == "main":
        use_aux = False
    else:
        use_aux = aux_dir is not None

    df = main_df.copy()
    if use_aux and aux_dir is not None:
        aux_path = Path(aux_dir)
        if aux_path.exists():
            for table_name in AUX_TABLES:
                agg_df = _aggregate_aux_table(aux_path / table_name, id_col=id_col)
                if agg_df is not None:
                    before = df
                    df = df.merge(agg_df, on=id_col, how="left")
                    merge_report = validate_merged_table(before, df, id_col=id_col)
                    if not merge_report.is_valid:
                        raise ValueError("; ".join(merge_report.errors))

    excluded = set(drop_cols) | {id_col}
    feature_cols = [
        col
        for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]
    return df, feature_cols


def _read_optional_csv(aux_path: Optional[Path], filename: str) -> Optional[pd.DataFrame]:
    if aux_path is None:
        return None
    target = aux_path / filename
    if not target.is_file():
        return None
    return pd.read_csv(target)


def build_v2_feature_matrix(
    main_df: pd.DataFrame,
    aux_dir: Optional[Union[str, Path]] = None,
    blocks: Sequence[str] = ("main",),
    include_process: bool = False,
    drop_ae_block: bool = False,
    main_subset: str = "full",
    include_interactions: bool = False,
    id_col: str = "USUBJID",
    drop_cols: Sequence[str] = ("PROGRESS", "PROGRESSDAY", "STUDYTYPE"),
    landmark_day: float = 99.0,
) -> Tuple[pd.DataFrame, List[str], Dict[str, List[str]]]:
    if main_subset not in ("full", "core_only", "core_plus_mh", "core_plus_mh_cm"):
        raise ValueError(f"unsupported main_subset: {main_subset}")
    normalized_blocks = [str(b).strip().lower() for b in blocks if str(b).strip()]
    for blk in normalized_blocks:
        if blk not in SUPPORTED_V2_BLOCKS:
            raise ValueError(f"unsupported V2 block: {blk}")

    df = main_df.copy()
    df[id_col] = df[id_col].astype(str)
    patient_ids = df[id_col].tolist()
    excluded = set(drop_cols) | {id_col}

    schema = load_feature_schema()
    main_block_cfg = schema.get("main_blocks", {})
    ae_prefixes = tuple(main_block_cfg.get("adverse_events_prefixes", ()))
    ae_cols = set(main_block_cfg.get("adverse_events_cols", ()))
    mh_prefixes = tuple(main_block_cfg.get("medical_history_prefixes", ("MHSOC_", "MHHLG_", "CMATC_")))
    mh_cols = set(main_block_cfg.get("medical_history_cols", ("MHCOUNT", "CMCOUNT")))

    block_map: Dict[str, List[str]] = {}
    selected_cols: List[str] = []

    if "main" in normalized_blocks:
        main_cols = [
            col
            for col in main_df.columns
            if col not in excluded and pd.api.types.is_numeric_dtype(main_df[col])
        ]
        if drop_ae_block or main_subset in ("core_only", "core_plus_mh", "core_plus_mh_cm"):
            main_cols = [
                col
                for col in main_cols
                if col not in ae_cols and not col.startswith(ae_prefixes)
            ]
        if main_subset == "core_only":
            main_cols = [
                col
                for col in main_cols
                if col not in mh_cols and not col.startswith(mh_prefixes)
            ]
        elif main_subset == "core_plus_mh":
            main_cols = [
                col
                for col in main_cols
                if col != "CMCOUNT" and not col.startswith("CMATC_")
            ]
        block_map["main"] = main_cols
        selected_cols.extend(main_cols)

    aux_blocks = [b for b in normalized_blocks if b != "main"]
    aux_path = Path(aux_dir) if aux_dir is not None else None
    if aux_blocks and (aux_path is None or not aux_path.is_dir()):
        raise FileNotFoundError(f"auxiliary directory required for blocks {aux_blocks}: {aux_dir}")

    for blk in aux_blocks:
        if blk == "vs":
            blk_df, clin_cols, proc_cols = extract_vs_features(
                _read_optional_csv(aux_path, "VS.csv"),
                patient_ids=patient_ids,
                id_col=id_col,
                landmark_day=landmark_day,
            )
        elif blk == "ecog":
            blk_df, clin_cols, proc_cols = extract_ecog_features(
                _read_optional_csv(aux_path, "ECOG.csv"),
                patient_ids=patient_ids,
                id_col=id_col,
                landmark_day=landmark_day,
            )
        elif blk == "ecg":
            blk_df, clin_cols, proc_cols = extract_ecg_features(
                _read_optional_csv(aux_path, "ECG.csv"),
                patient_ids=patient_ids,
                id_col=id_col,
                landmark_day=landmark_day,
            )
        elif blk == "qs":
            blk_df, clin_cols, proc_cols = extract_qs_features(
                _read_optional_csv(aux_path, "QS1.csv"),
                _read_optional_csv(aux_path, "QS2.csv"),
                patient_ids=patient_ids,
                id_col=id_col,
                landmark_day=landmark_day,
            )
        elif blk == "prior":
            blk_df, clin_cols, proc_cols = extract_prior_therapy_features(
                _read_optional_csv(aux_path, "PriorMED.csv"),
                _read_optional_csv(aux_path, "PriorRAD.csv"),
                _read_optional_csv(aux_path, "PriorSUR.csv"),
                patient_ids=patient_ids,
                id_col=id_col,
                landmark_day=landmark_day,
            )
        else:
            continue

        before = df
        df = df.merge(blk_df, on=id_col, how="left")
        merge_report = validate_merged_table(before, df, id_col=id_col)
        if not merge_report.is_valid:
            raise ValueError("; ".join(merge_report.errors))

        block_map[blk] = list(clin_cols)
        selected_cols.extend(clin_cols)
        if include_process and proc_cols:
            block_map[f"{blk}_process"] = list(proc_cols)
            selected_cols.extend(proc_cols)

    if include_interactions:
        df, int_cols = build_clinical_interactions(df)
        if int_cols:
            block_map["interactions"] = list(int_cols)
            selected_cols.extend(int_cols)

    return df, selected_cols, block_map


class TabularPreprocessor:
    def __init__(self) -> None:
        self.medians_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None
        self.active_mask_: Optional[np.ndarray] = None
        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame) -> "TabularPreprocessor":
        self.feature_names_ = list(X.columns)
        arr = X.to_numpy(dtype=float, copy=True)
        arr[~np.isfinite(arr)] = np.nan

        all_nan = np.all(np.isnan(arr), axis=0)
        medians = np.zeros(arr.shape[1], dtype=float)
        if np.any(~all_nan):
            medians[~all_nan] = np.nanmedian(arr[:, ~all_nan], axis=0)

        filled = np.where(np.isnan(arr), medians, arr)
        means = filled.mean(axis=0)
        stds = filled.std(axis=0)
        active = (~all_nan) & (stds > 1e-12)
        safe_stds = np.where(active, stds, 1.0)

        self.medians_ = medians
        self.means_ = means
        self.stds_ = safe_stds
        self.active_mask_ = active
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if (
            self.medians_ is None
            or self.means_ is None
            or self.stds_ is None
            or self.active_mask_ is None
        ):
            raise RuntimeError("TabularPreprocessor must be fitted before transform")

        aligned = X.reindex(columns=self.feature_names_)
        arr = aligned.to_numpy(dtype=float, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        filled = np.where(np.isnan(arr), self.medians_, arr)
        scaled = (filled - self.means_) / self.stds_
        scaled[:, ~self.active_mask_] = 0.0
        return np.clip(scaled, -10.0, 10.0)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)
