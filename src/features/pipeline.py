from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.data.contracts import AUX_TABLES, validate_merged_table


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

    use_aux = False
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
