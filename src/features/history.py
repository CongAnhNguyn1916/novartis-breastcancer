from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from src.validation.metrics import harrell_c_index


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
        out["MH_HAS_RECORD"] = (
            pd.to_numeric(out["MHCOUNT"], errors="coerce").fillna(0.0) > 0.0
        ).astype(np.float64)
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
    if "folds" in split_artifact:
        seed_key = str(split_artifact["seeds"][0])
        fold_entries = [np.asarray(f["train_indices"], dtype=int) for f in split_artifact["folds"][seed_key]]
    else:
        fold_entries = [np.asarray(split_artifact["train_indices"], dtype=int)]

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
        fold_pos = [int(np.sum(full_vals[idx] == 1.0)) for idx in fold_entries]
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


def verify_rare_mh_preservation(
    df: pd.DataFrame,
    split_artifact: Dict[str, Any],
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    max_positives: int = 10,
) -> Dict[str, Any]:
    mh_cols = [c for c in df.columns if c.startswith("MHSOC_") or c.startswith("MHHLG_")]
    y_time = df[time_col].to_numpy(dtype=np.float64)
    y_event = df[event_col].to_numpy(dtype=np.int64)
    coverage = audit_rare_binary_fold_coverage(df, split_artifact, mh_cols, min_positive=max_positives)

    detailed: List[Dict[str, Any]] = []
    for item in coverage:
        col = item["column"]
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        pos_idx = np.flatnonzero(vals == 1.0)
        try:
            full_c = harrell_c_index(y_time, y_event, vals)
        except ValueError:
            full_c = 0.5
        base_sign = np.sign(full_c - 0.5)
        sign_flipped = False
        for drop_i in pos_idx:
            keep = np.ones(len(vals), dtype=bool)
            keep[drop_i] = False
            try:
                lopo_c = harrell_c_index(y_time[keep], y_event[keep], vals[keep])
            except ValueError:
                lopo_c = 0.5
            if base_sign != 0 and np.sign(lopo_c - 0.5) != base_sign:
                sign_flipped = True
                break

        status = (
            "preserve_for_research_insufficient_evidence"
            if item["total_positive"] < 5 or sign_flipped
            else "preserve_candidate"
        )
        detailed.append(
            {
                **item,
                "univariate_c_shift": round(float(full_c - 0.5), 6),
                "lopo_sign_flipped": bool(sign_flipped),
                "status": status,
            }
        )

    return {
        "n_rare_mh_columns": len(detailed),
        "columns": detailed,
        "note": "rare binary MH columns preserved for research; univariate shifts do not imply clinical causality",
    }
