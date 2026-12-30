from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .metrics import harrell_c_index


def repeated_cv_evaluate(
    df: pd.DataFrame,
    model_factory: Callable[[], Any],
    feature_cols: Sequence[str],
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    n_folds: int = 5,
    seeds: Sequence[int] = (17, 43, 71),
) -> Dict[str, Any]:
    y_event = df[event_col].to_numpy(dtype=int)
    y_time = df[time_col].to_numpy(dtype=float)
    X = df.loc[:, list(feature_cols)]

    fold_scores: List[float] = []
    seed_scores: Dict[int, List[float]] = {}
    oof_accumulator = np.zeros(len(df), dtype=float)
    oof_counts = np.zeros(len(df), dtype=float)

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
        current_seed_scores: List[float] = []
        for train_idx, val_idx in skf.split(X, y_event):
            model = model_factory()
            model.fit(X.iloc[train_idx], y_time[train_idx], y_event[train_idx])
            val_preds = np.asarray(model.predict(X.iloc[val_idx]), dtype=float)
            score = harrell_c_index(y_time[val_idx], y_event[val_idx], val_preds)
            fold_scores.append(score)
            current_seed_scores.append(score)
            oof_accumulator[val_idx] += val_preds
            oof_counts[val_idx] += 1.0
        seed_scores[int(seed)] = current_seed_scores

    oof_preds = np.divide(
        oof_accumulator,
        np.where(oof_counts > 0, oof_counts, 1.0),
    )
    return {
        "cv_mean": float(np.mean(fold_scores)),
        "cv_std": float(np.std(fold_scores, ddof=0)),
        "fold_scores": fold_scores,
        "seed_scores": seed_scores,
        "oof_predictions": oof_preds,
        "n_folds": int(n_folds),
        "seeds": [int(s) for s in seeds],
    }


def domain_shift_stress_test(
    df: pd.DataFrame,
    model_factory: Callable[[], Any],
    feature_cols: Sequence[str],
    group_col: str = "STUDYTYPE",
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
) -> Dict[str, Any]:
    if group_col not in df.columns:
        return {
            "group_col": group_col,
            "groups": {},
            "mean_c_index": None,
            "note": f"column {group_col} missing from dataframe",
        }

    unique_groups = df[group_col].dropna().unique().tolist()
    if len(unique_groups) < 2:
        return {
            "group_col": group_col,
            "groups": {},
            "mean_c_index": None,
            "note": f"fewer than 2 groups in {group_col}; cannot run leave-one-group-out stress test",
        }

    y_event = df[event_col].to_numpy(dtype=int)
    y_time = df[time_col].to_numpy(dtype=float)
    X = df.loc[:, list(feature_cols)]

    group_scores: Dict[str, Optional[float]] = {}
    valid_scores: List[float] = []
    for group_val in unique_groups:
        val_mask = (df[group_col] == group_val).to_numpy()
        train_mask = ~val_mask
        if train_mask.sum() < 2 or val_mask.sum() < 2:
            group_scores[str(group_val)] = None
            continue
        model = model_factory()
        model.fit(X.iloc[train_mask], y_time[train_mask], y_event[train_mask])
        preds = np.asarray(model.predict(X.iloc[val_mask]), dtype=float)
        try:
            score = harrell_c_index(y_time[val_mask], y_event[val_mask], preds)
        except ValueError:
            group_scores[str(group_val)] = None
            continue
        group_scores[str(group_val)] = score
        valid_scores.append(score)

    return {
        "group_col": group_col,
        "groups": group_scores,
        "mean_c_index": float(np.mean(valid_scores)) if valid_scores else None,
        "note": "stress test only; not a direct metric on unlabeled target domains",
    }
