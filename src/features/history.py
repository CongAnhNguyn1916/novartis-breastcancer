from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd


def select_mh_columns(columns: Sequence[str], mode: str = "both") -> List[str]:
    if mode not in ("detailed", "parent", "both"):
        raise ValueError(f"unsupported MH mode: {mode}")
    cols = [str(c) for c in columns]
    selected: List[str] = []
    for col in cols:
        if col == "MHCOUNT":
            selected.append(col)
        elif mode == "detailed" and col.startswith("MHHLG_"):
            selected.append(col)
        elif mode == "parent" and col.startswith("MHSOC_"):
            selected.append(col)
        elif mode == "both" and (col.startswith("MHSOC_") or col.startswith("MHHLG_")):
            selected.append(col)
    return selected


def add_mh_presence_feature(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    mh_cols = [c for c in out.columns if c.startswith("MHSOC_") or c.startswith("MHHLG_")]
    if mh_cols:
        has_any_obs = out[mh_cols].notna().any(axis=1)
        out["MH_HAS_RECORD"] = has_any_obs.astype(np.float64)
    elif "MHCOUNT" in out.columns:
        out["MH_HAS_RECORD"] = (pd.to_numeric(out["MHCOUNT"], errors="coerce").fillna(0.0) > 0.0).astype(np.float64)
    else:
        out["MH_HAS_RECORD"] = 0.0
    return out


def audit_rare_binary_fold_coverage(
    df: pd.DataFrame,
    split_artifact: Dict[str, Any],
    cols: Sequence[str],
    min_positive: int = 10,
) -> List[Dict[str, Any]]:
    report: List[Dict[str, Any]] = []
    seed_key = str(split_artifact["seeds"][0])
    folds = split_artifact["folds"][seed_key]

    for col in cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        uniq = set(series.unique().tolist())
        if not uniq.issubset({0.0, 1.0}):
            continue
        full_vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        total_pos = int(np.sum(full_vals == 1.0))
        if total_pos >= min_positive:
            continue
        fold_pos = [
            int(np.sum(full_vals[np.asarray(f["train_indices"], dtype=int)] == 1.0))
            for f in folds
        ]
        report.append(
            {
                "column": str(col),
                "total_positive": total_pos,
                "train_fold_positives": fold_pos,
                "min_train_fold_positive": min(fold_pos) if fold_pos else 0,
                "folds_with_zero_positive": int(sum(1 for x in fold_pos if x == 0)),
            }
        )
    return report
