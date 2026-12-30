from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .metrics import harrell_c_index
from .splits import verify_splits


def paired_bootstrap_c_index_diff(
    event_times,
    event_observed,
    pred_a,
    pred_b,
    n_boot: int = 300,
    seed: int = 17,
) -> Dict[str, Any]:
    times = np.asarray(event_times, dtype=np.float64)
    events = np.asarray(event_observed, dtype=np.int64)
    a = np.asarray(pred_a, dtype=np.float64)
    b = np.asarray(pred_b, dtype=np.float64)
    n = len(times)
    if not (len(events) == len(a) == len(b) == n):
        raise ValueError("all arrays must share identical length")

    rng = np.random.default_rng(int(seed))
    diffs: List[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        t_s = times[idx]
        e_s = events[idx]
        try:
            c_a = harrell_c_index(t_s, e_s, a[idx])
            c_b = harrell_c_index(t_s, e_s, b[idx])
        except ValueError:
            continue
        diffs.append(float(c_a - c_b))

    if not diffs:
        return {
            "mean_diff": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "prob_a_better": None,
            "n_valid_boot": 0,
            "note": "conditional uncertainty given fitted predictions",
        }

    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "mean_diff": float(np.mean(arr)),
        "ci_95_low": float(np.quantile(arr, 0.025)),
        "ci_95_high": float(np.quantile(arr, 0.975)),
        "prob_a_better": float(np.mean(arr > 0.0)),
        "n_valid_boot": int(arr.size),
        "note": "conditional uncertainty given fitted predictions; not refit or cohort independence",
    }


def paired_oof_bootstrap(
    df: pd.DataFrame,
    oof_by_seed_a: Dict[int, np.ndarray],
    oof_by_seed_b: Dict[int, np.ndarray],
    split_artifact: Dict[str, Any],
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    n_boot: int = 200,
    seed: int = 17,
) -> Dict[str, Any]:
    verify_splits(split_artifact, len(df))
    times = df[time_col].to_numpy(dtype=np.float64)
    events = df[event_col].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(int(seed))

    common_seeds = sorted(set(int(s) for s in oof_by_seed_a) & set(int(s) for s in oof_by_seed_b))
    if not common_seeds:
        raise ValueError("no overlapping seeds between oof_by_seed_a and oof_by_seed_b")

    boot_means: List[float] = []
    for _ in range(int(n_boot)):
        fold_diffs: List[float] = []
        for s in common_seeds:
            a = np.asarray(oof_by_seed_a[s], dtype=np.float64)
            b = np.asarray(oof_by_seed_b[s], dtype=np.float64)
            for fold_entry in split_artifact["folds"][str(s)]:
                val_idx = np.asarray(fold_entry["val_indices"], dtype=int)
                sampled = rng.choice(val_idx, size=val_idx.size, replace=True)
                try:
                    c_a = harrell_c_index(times[sampled], events[sampled], a[sampled])
                    c_b = harrell_c_index(times[sampled], events[sampled], b[sampled])
                except ValueError:
                    continue
                fold_diffs.append(float(c_a - c_b))
        if fold_diffs:
            boot_means.append(float(np.mean(fold_diffs)))

    if not boot_means:
        return {
            "mean_diff": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "prob_a_better": None,
            "n_valid_boot": 0,
            "note": "conditional within-fold OOF bootstrap uncertainty",
        }

    arr = np.asarray(boot_means, dtype=np.float64)
    return {
        "mean_diff": float(np.mean(arr)),
        "ci_95_low": float(np.quantile(arr, 0.025)),
        "ci_95_high": float(np.quantile(arr, 0.975)),
        "prob_a_better": float(np.mean(arr > 0.0)),
        "n_valid_boot": int(arr.size),
        "note": "conditional within-fold OOF bootstrap uncertainty; folds share patients across seeds",
    }
