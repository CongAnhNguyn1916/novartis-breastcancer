import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .metrics import METRIC_ID, harrell_c_index, harrell_c_index_with_counts
from .splits import create_fixed_splits, verify_splits


def repeated_cv_evaluate(
    df: pd.DataFrame,
    model_factory: Callable[[], Any],
    feature_cols: Sequence[str],
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    n_folds: int = 5,
    seeds: Sequence[int] = (17, 43, 71),
    split_artifact: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    y_event = df[event_col].to_numpy(dtype=int)
    y_time = df[time_col].to_numpy(dtype=float)
    X = df.loc[:, list(feature_cols)]

    if split_artifact is None:
        splits = create_fixed_splits(
            df=df,
            event_col=event_col,
            time_col=time_col,
            n_folds=n_folds,
            seeds=seeds,
        )
    else:
        verify_splits(split_artifact, len(df))
        splits = split_artifact

    active_seeds = [int(s) for s in splits["seeds"]]
    active_n_folds = int(splits["n_folds"])

    fold_scores: List[float] = []
    fold_records: List[Dict[str, Any]] = []
    seed_scores: Dict[int, List[float]] = {}
    oof_by_seed: Dict[int, np.ndarray] = {}
    rank_accumulator = np.zeros(len(df), dtype=float)

    for seed in active_seeds:
        seed_folds = splits["folds"][str(seed)]
        current_seed_scores: List[float] = []
        seed_oof = np.full(len(df), np.nan, dtype=float)

        for fold_entry in seed_folds:
            fold_idx = int(fold_entry["fold"])
            train_idx = np.asarray(fold_entry["train_indices"], dtype=int)
            val_idx = np.asarray(fold_entry["val_indices"], dtype=int)

            t0 = time.monotonic()
            model = model_factory()
            model.fit(X.iloc[train_idx], y_time[train_idx], y_event[train_idx])
            val_preds = np.asarray(model.predict(X.iloc[val_idx]), dtype=float)
            score, n_pairs, n_events = harrell_c_index_with_counts(
                y_time[val_idx], y_event[val_idx], val_preds
            )
            elapsed = float(time.monotonic() - t0)

            fold_scores.append(score)
            current_seed_scores.append(score)
            seed_oof[val_idx] = val_preds
            fold_records.append(
                {
                    "seed": seed,
                    "fold": fold_idx,
                    "c_registry": score,
                    "n_val": int(len(val_idx)),
                    "n_events": int(n_events),
                    "n_pairs": int(n_pairs),
                    "runtime_sec": elapsed,
                }
            )

        if not np.all(np.isfinite(seed_oof)):
            raise ValueError(f"seed {seed}: OOF predictions contain non-finite values")
        oof_by_seed[seed] = seed_oof
        seed_ranks = (rankdata(seed_oof, method="average") - 0.5) / float(len(df))
        rank_accumulator += seed_ranks
        seed_scores[seed] = current_seed_scores

    cv_mean = float(np.mean(fold_scores))
    cv_std = float(np.std(fold_scores, ddof=0))
    oof_preds = rank_accumulator / float(len(active_seeds))

    return {
        "metric_id": METRIC_ID,
        "split_id": splits.get("split_id", "fixed_v2"),
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "c_registry_mean": cv_mean,
        "c_registry_std": cv_std,
        "c_trial": None,
        "official_score": None,
        "fold_scores": fold_scores,
        "fold_records": fold_records,
        "seed_scores": seed_scores,
        "oof_by_seed": oof_by_seed,
        "oof_predictions": oof_preds,
        "n_folds": active_n_folds,
        "seeds": active_seeds,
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
