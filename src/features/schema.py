from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import yaml

from src.data.paths import resolve_config_path


MISSING_TOKEN = "__missing__"
UNKNOWN_TOKEN = "__unknown__"
OTHER_TOKEN = "__other__"


def load_feature_schema(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    schema_path = Path(path) if path is not None else resolve_config_path("feature_schema.yaml")
    data = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    return data or {}


def profile_dataframe(
    df: pd.DataFrame,
    exclude_cols: Sequence[str] = ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"),
) -> List[Dict[str, Any]]:
    excluded = set(exclude_cols)
    profiles: List[Dict[str, Any]] = []
    for col in df.columns:
        if col in excluded:
            continue
        series = df[col]
        missing_pct = float(series.isna().mean()) if len(series) > 0 else 0.0
        nunique = int(series.nunique(dropna=True))
        entry: Dict[str, Any] = {
            "name": str(col),
            "dtype": str(series.dtype),
            "missing_pct": round(missing_pct, 6),
            "nunique": nunique,
            "min": None,
            "max": None,
        }
        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            if not non_null.empty:
                vals = non_null.to_numpy(dtype=float)
                finite = vals[np.isfinite(vals)]
                if finite.size > 0:
                    entry["min"] = float(np.min(finite))
                    entry["max"] = float(np.max(finite))
        profiles.append(entry)
    return profiles


def _normalize_category_series(
    series: pd.Series,
    unknown_codes: Set[str],
) -> List[str]:
    tokens: List[str] = []
    for value in series.tolist():
        if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
            tokens.append(MISSING_TOKEN)
            continue
        if isinstance(value, (int, np.integer)):
            token = str(int(value))
        elif isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                tokens.append(MISSING_TOKEN)
                continue
            token = str(int(value)) if float(value).is_integer() else str(value)
        else:
            token = str(value).strip()
        if token in unknown_codes:
            tokens.append(UNKNOWN_TOKEN)
        else:
            tokens.append(token)
    return tokens


def _format_code_set(codes: Sequence[Any]) -> Set[str]:
    result: Set[str] = set()
    for code in codes:
        if isinstance(code, (int, np.integer)):
            result.add(str(int(code)))
        elif isinstance(code, (float, np.floating)) and float(code).is_integer():
            result.add(str(int(code)))
        else:
            result.add(str(code).strip())
    return result


class SchemaAwarePreprocessor:
    def __init__(
        self,
        categorical_unknown_codes: Optional[Mapping[str, Sequence[Any]]] = None,
        min_category_freq: int = 10,
        max_missing_rate: float = 0.98,
        clip_value: float = 10.0,
        add_missing_indicators: bool = False,
        preserve_rare_binary: bool = True,
    ) -> None:
        self.categorical_unknown_codes: Dict[str, Set[str]] = {
            str(k): _format_code_set(v or [])
            for k, v in (categorical_unknown_codes or {}).items()
        }
        self.min_category_freq = int(min_category_freq)
        self.max_missing_rate = float(max_missing_rate)
        self.clip_value = float(clip_value)
        self.add_missing_indicators = bool(add_missing_indicators)
        self.preserve_rare_binary = bool(preserve_rare_binary)

        self.cat_cols_: List[str] = []
        self.num_cols_: List[str] = []
        self.kept_num_cols_: List[str] = []
        self.missing_ind_cols_: List[str] = []
        self.medians_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None
        self.cat_levels_: Dict[str, List[str]] = {}
        self.output_feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame) -> "SchemaAwarePreprocessor":
        self.cat_cols_ = [col for col in X.columns if col in self.categorical_unknown_codes]
        cat_set = set(self.cat_cols_)
        self.num_cols_ = [col for col in X.columns if col not in cat_set]

        kept_num_cols: List[str] = []
        missing_ind_cols: List[str] = []
        medians_list: List[float] = []
        means_list: List[float] = []
        stds_list: List[float] = []

        if self.num_cols_:
            num_arr = X.loc[:, self.num_cols_].to_numpy(dtype=np.float64, copy=True)
            num_arr[~np.isfinite(num_arr)] = np.nan
            for idx, col in enumerate(self.num_cols_):
                col_vals = num_arr[:, idx]
                miss_rate = float(np.mean(np.isnan(col_vals)))
                if miss_rate >= 1.0:
                    continue
                non_nan = col_vals[~np.isnan(col_vals)]
                uniq = set(np.unique(non_nan).tolist())
                is_rare_bin = (
                    self.preserve_rare_binary
                    and uniq.issubset({0.0, 1.0})
                    and len(uniq) == 2
                )
                if miss_rate > self.max_missing_rate and not is_rare_bin:
                    continue
                median = float(np.nanmedian(col_vals))
                filled = np.where(np.isnan(col_vals), median, col_vals)
                std = float(np.std(filled))
                if std <= 1e-12 and not is_rare_bin:
                    continue
                if std <= 1e-12:
                    continue
                mean = float(np.mean(filled))
                kept_num_cols.append(col)
                medians_list.append(median)
                means_list.append(mean)
                stds_list.append(std)
                if self.add_missing_indicators and miss_rate > 0.0:
                    missing_ind_cols.append(col)

        self.kept_num_cols_ = kept_num_cols
        self.missing_ind_cols_ = missing_ind_cols
        self.medians_ = np.asarray(medians_list, dtype=np.float64)
        self.means_ = np.asarray(means_list, dtype=np.float64)
        self.stds_ = np.asarray(stds_list, dtype=np.float64)

        self.cat_levels_ = {}
        for col in self.cat_cols_:
            tokens = _normalize_category_series(X[col], self.categorical_unknown_codes[col])
            counts: Dict[str, int] = {}
            for tok in tokens:
                counts[tok] = counts.get(tok, 0) + 1
            kept = {
                tok
                for tok, cnt in counts.items()
                if cnt >= self.min_category_freq or tok in (UNKNOWN_TOKEN, MISSING_TOKEN)
            }
            has_rare = any(
                cnt < self.min_category_freq and tok not in (UNKNOWN_TOKEN, MISSING_TOKEN)
                for tok, cnt in counts.items()
            )
            if has_rare:
                kept.add(OTHER_TOKEN)
            self.cat_levels_[col] = sorted(kept)

        out_names: List[str] = list(self.kept_num_cols_)
        out_names.extend([f"{col}__ISNA" for col in self.missing_ind_cols_])
        for col in self.cat_cols_:
            out_names.extend([f"{col}__{lvl}" for lvl in self.cat_levels_[col]])
        self.output_feature_names_ = out_names
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.medians_ is None or self.means_ is None or self.stds_ is None:
            raise RuntimeError("SchemaAwarePreprocessor must be fitted before transform")

        n_rows = len(X)
        blocks: List[np.ndarray] = []

        if self.kept_num_cols_:
            aligned_num = X.reindex(columns=self.kept_num_cols_)
            arr = aligned_num.to_numpy(dtype=np.float64, copy=True)
            arr[~np.isfinite(arr)] = np.nan
            filled = np.where(np.isnan(arr), self.medians_, arr)
            scaled = (filled - self.means_) / self.stds_
            scaled = np.clip(scaled, -self.clip_value, self.clip_value)
            blocks.append(scaled)

        if self.missing_ind_cols_:
            aligned_miss = X.reindex(columns=self.missing_ind_cols_)
            miss_arr = aligned_miss.to_numpy(dtype=np.float64, copy=True)
            miss_arr[~np.isfinite(miss_arr)] = np.nan
            ind_arr = np.isnan(miss_arr).astype(np.float64)
            blocks.append(ind_arr)

        for col in self.cat_cols_:
            levels = self.cat_levels_[col]
            if not levels:
                continue
            level_to_idx = {lvl: i for i, lvl in enumerate(levels)}
            mat = np.zeros((n_rows, len(levels)), dtype=np.float64)
            if col in X.columns:
                tokens = _normalize_category_series(X[col], self.categorical_unknown_codes[col])
            else:
                tokens = [MISSING_TOKEN] * n_rows
            other_idx = level_to_idx.get(OTHER_TOKEN)
            for row_i, tok in enumerate(tokens):
                col_i = level_to_idx.get(tok, other_idx)
                if col_i is not None:
                    mat[row_i, col_i] = 1.0
            blocks.append(mat)

        if not blocks:
            return np.zeros((n_rows, 0), dtype=np.float64)
        out = np.hstack(blocks)
        if not np.all(np.isfinite(out)):
            raise ValueError("SchemaAwarePreprocessor produced non-finite values")
        return out

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)
