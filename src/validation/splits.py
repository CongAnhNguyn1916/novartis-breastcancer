import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def build_stratification_labels(
    event_times,
    event_observed,
    n_folds: int = 5,
    max_time_bins: int = 4,
) -> Tuple[np.ndarray, int]:
    times = np.asarray(event_times, dtype=float)
    events = np.asarray(event_observed, dtype=int)
    if len(times) != len(events):
        raise ValueError("event_times and event_observed must share length")

    for n_bins in range(int(max_time_bins), 1, -1):
        labels = np.full(len(events), -1, dtype=int)
        feasible = True
        for ev_val in (0, 1):
            mask = events == ev_val
            ev_count = int(np.sum(mask))
            if ev_count < n_folds:
                feasible = False
                break
            ev_times = times[mask]
            try:
                binned = pd.qcut(
                    ev_times,
                    q=n_bins,
                    labels=False,
                    duplicates="drop",
                )
            except ValueError:
                feasible = False
                break
            bin_arr = np.asarray(binned, dtype=int)
            labels[mask] = ev_val * 10 + bin_arr
        if not feasible or np.any(labels < 0):
            continue
        _, counts = np.unique(labels, return_counts=True)
        if np.all(counts >= n_folds):
            return labels, n_bins

    _, ev_counts = np.unique(events, return_counts=True)
    if np.any(ev_counts < n_folds):
        raise ValueError(
            f"cannot create {n_folds} stratified folds; smallest event class has {int(ev_counts.min())} samples"
        )
    return events.copy(), 1


def verify_splits(artifact: Dict[str, Any], n_samples: int) -> None:
    n_folds = int(artifact["n_folds"])
    seeds = artifact["seeds"]
    folds_by_seed = artifact["folds"]

    if int(artifact["n_samples"]) != int(n_samples):
        raise ValueError(
            f"split n_samples mismatch: artifact={artifact['n_samples']}, data={n_samples}"
        )

    expected_all = set(range(n_samples))
    for seed in seeds:
        seed_key = str(seed)
        if seed_key not in folds_by_seed:
            raise ValueError(f"missing folds for seed {seed}")
        seed_folds = folds_by_seed[seed_key]
        if len(seed_folds) != n_folds:
            raise ValueError(f"seed {seed}: expected {n_folds} folds, got {len(seed_folds)}")

        val_seen = np.zeros(n_samples, dtype=int)
        for fold_entry in seed_folds:
            train_idx = fold_entry["train_indices"]
            val_idx = fold_entry["val_indices"]
            train_set = set(train_idx)
            val_set = set(val_idx)
            if len(train_set) != len(train_idx) or len(val_set) != len(val_idx):
                raise ValueError(f"seed {seed} fold {fold_entry['fold']}: duplicate indices")
            if train_set & val_set:
                raise ValueError(f"seed {seed} fold {fold_entry['fold']}: train/val overlap")
            if (train_set | val_set) != expected_all:
                raise ValueError(f"seed {seed} fold {fold_entry['fold']}: incomplete sample union")
            for idx in val_idx:
                val_seen[idx] += 1

        if not np.all(val_seen == 1):
            raise ValueError(f"seed {seed}: each sample must appear in validation exactly once")


def create_fixed_splits(
    df: pd.DataFrame,
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    n_folds: int = 5,
    seeds: Sequence[int] = (17, 43, 71),
    max_time_bins: int = 4,
    dataset_hash: Optional[str] = None,
    split_id: str = "fixed_v2",
) -> Dict[str, Any]:
    y_event = df[event_col].to_numpy(dtype=int)
    y_time = df[time_col].to_numpy(dtype=float)
    strat_labels, used_bins = build_stratification_labels(
        event_times=y_time,
        event_observed=y_event,
        n_folds=n_folds,
        max_time_bins=max_time_bins,
    )

    folds_by_seed: Dict[str, List[Dict[str, Any]]] = {}
    indices = np.arange(len(df), dtype=int)
    seed_list = [int(s) for s in seeds]

    for seed in seed_list:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        seed_folds: List[Dict[str, Any]] = []
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(indices, strat_labels)):
            seed_folds.append(
                {
                    "fold": int(fold_idx),
                    "train_indices": [int(i) for i in train_idx.tolist()],
                    "val_indices": [int(i) for i in val_idx.tolist()],
                }
            )
        folds_by_seed[str(seed)] = seed_folds

    artifact: Dict[str, Any] = {
        "split_id": split_id,
        "dataset_hash": dataset_hash,
        "n_samples": int(len(df)),
        "n_folds": int(n_folds),
        "seeds": seed_list,
        "stratification": f"event_x_{used_bins}_time_bins" if used_bins > 1 else "event_only",
        "time_bins": int(used_bins),
        "folds": folds_by_seed,
    }
    verify_splits(artifact, len(df))
    return artifact


def save_splits(artifact: Dict[str, Any], path: Union[str, Path]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    verify_splits(artifact, int(artifact["n_samples"]))
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return out_path


def load_splits(
    path: Union[str, Path],
    expected_dataset_hash: Optional[str] = None,
    expected_n_samples: Optional[int] = None,
) -> Dict[str, Any]:
    in_path = Path(path)
    artifact = json.loads(in_path.read_text(encoding="utf-8"))
    if expected_dataset_hash is not None and artifact.get("dataset_hash") != expected_dataset_hash:
        raise ValueError(
            f"dataset_hash mismatch for split {in_path}: "
            f"expected {expected_dataset_hash}, got {artifact.get('dataset_hash')}"
        )
    n_samples = int(expected_n_samples) if expected_n_samples is not None else int(artifact["n_samples"])
    verify_splits(artifact, n_samples)
    return artifact


def create_holdout_split_60_20_20(
    df: pd.DataFrame,
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    seed: int = 17,
    max_time_bins: int = 4,
    dataset_hash: Optional[str] = None,
) -> Dict[str, Any]:
    y_event = df[event_col].to_numpy(dtype=int)
    y_time = df[time_col].to_numpy(dtype=float)
    strat_labels, used_bins = build_stratification_labels(
        event_times=y_time,
        event_observed=y_event,
        n_folds=5,
        max_time_bins=max_time_bins,
    )

    indices = np.arange(len(df), dtype=int)
    skf_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))
    dev_idx, test_idx = next(skf_outer.split(indices, strat_labels))

    dev_labels = strat_labels[dev_idx]
    skf_inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=int(seed))
    rel_train, rel_val = next(skf_inner.split(dev_idx, dev_labels))
    train_idx = dev_idx[rel_train]
    val_idx = dev_idx[rel_val]

    train_set = set(train_idx.tolist())
    val_set = set(val_idx.tolist())
    test_set = set(test_idx.tolist())
    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise ValueError("60/20/20 holdout split contains overlapping indices")
    if (train_set | val_set | test_set) != set(range(len(df))):
        raise ValueError("60/20/20 holdout split does not cover all samples")

    return {
        "split_id": f"internal_holdout_60_20_20_seed_{int(seed)}",
        "dataset_hash": dataset_hash,
        "seed": int(seed),
        "n_samples": int(len(df)),
        "stratification": f"event_x_{used_bins}_time_bins" if used_bins > 1 else "event_only",
        "is_internal_holdout": True,
        "note": "internal holdout split only; not an independent Trial cohort",
        "train_indices": [int(i) for i in np.sort(train_idx).tolist()],
        "val_indices": [int(i) for i in np.sort(val_idx).tolist()],
        "test_indices": [int(i) for i in np.sort(test_idx).tolist()],
        "counts": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "events": {
            "train": int(np.sum(y_event[train_idx] == 1)),
            "val": int(np.sum(y_event[val_idx] == 1)),
            "test": int(np.sum(y_event[test_idx] == 1)),
        },
    }


def verify_holdout_split(artifact: Dict[str, Any], n_samples: int) -> None:
    if int(artifact["n_samples"]) != int(n_samples):
        raise ValueError(
            f"holdout n_samples mismatch: artifact={artifact['n_samples']}, data={n_samples}"
        )
    train_set = set(int(i) for i in artifact["train_indices"])
    val_set = set(int(i) for i in artifact["val_indices"])
    test_set = set(int(i) for i in artifact["test_indices"])
    if len(train_set) != len(artifact["train_indices"]):
        raise ValueError("holdout train_indices contains duplicates")
    if len(val_set) != len(artifact["val_indices"]):
        raise ValueError("holdout val_indices contains duplicates")
    if len(test_set) != len(artifact["test_indices"]):
        raise ValueError("holdout test_indices contains duplicates")
    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise ValueError("holdout split contains overlapping indices")
    if (train_set | val_set | test_set) != set(range(n_samples)):
        raise ValueError("holdout split does not cover all samples")


def create_group_holdout_split_60_20_20(
    df: pd.DataFrame,
    group_col: str,
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    seed: int = 17,
    dataset_hash: Optional[str] = None,
) -> Dict[str, Any]:
    if group_col not in df.columns:
        raise ValueError(f"group column {group_col} missing from dataframe")
    if df[group_col].isna().any():
        raise ValueError(f"group column {group_col} contains null values")

    y_event = df[event_col].to_numpy(dtype=int)
    groups = df[group_col].astype(str)
    group_counts = groups.value_counts()
    if len(group_counts) < 3:
        raise ValueError(
            f"at least 3 unique groups required in {group_col}; found {len(group_counts)}"
        )

    rng = np.random.default_rng(int(seed))
    ordered_groups = list(group_counts.index)
    rng.shuffle(ordered_groups)
    ordered_groups.sort(key=lambda g: int(group_counts[g]), reverse=True)

    n_total = len(df)
    targets = {"train": 0.6 * n_total, "val": 0.2 * n_total, "test": 0.2 * n_total}
    assigned_groups: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    assigned_sizes: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for idx, grp in enumerate(ordered_groups):
        if idx < 3:
            bucket = ("train", "val", "test")[idx]
        else:
            bucket = max(
                ("train", "val", "test"),
                key=lambda b: (targets[b] - assigned_sizes[b]) / targets[b],
            )
        assigned_groups[bucket].append(grp)
        assigned_sizes[bucket] += int(group_counts[grp])

    train_idx = np.flatnonzero(groups.isin(assigned_groups["train"]).to_numpy())
    val_idx = np.flatnonzero(groups.isin(assigned_groups["val"]).to_numpy())
    test_idx = np.flatnonzero(groups.isin(assigned_groups["test"]).to_numpy())

    artifact = {
        "split_id": f"group_holdout_60_20_20_{group_col}_seed_{int(seed)}",
        "dataset_hash": dataset_hash,
        "seed": int(seed),
        "n_samples": int(n_total),
        "group_col": group_col,
        "stratification": "group_greedy_60_20_20",
        "is_internal_holdout": True,
        "groups": assigned_groups,
        "train_indices": [int(i) for i in train_idx.tolist()],
        "val_indices": [int(i) for i in val_idx.tolist()],
        "test_indices": [int(i) for i in test_idx.tolist()],
        "counts": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "events": {
            "train": int(np.sum(y_event[train_idx] == 1)),
            "val": int(np.sum(y_event[val_idx] == 1)),
            "test": int(np.sum(y_event[test_idx] == 1)),
        },
    }
    verify_holdout_split(artifact, n_total)
    return artifact


def save_holdout_split(artifact: Dict[str, Any], path: Union[str, Path]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    verify_holdout_split(artifact, int(artifact["n_samples"]))
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return out_path


def load_holdout_split(
    path: Union[str, Path],
    expected_dataset_hash: Optional[str] = None,
    expected_n_samples: Optional[int] = None,
) -> Dict[str, Any]:
    in_path = Path(path)
    artifact = json.loads(in_path.read_text(encoding="utf-8"))
    if expected_dataset_hash is not None and artifact.get("dataset_hash") != expected_dataset_hash:
        raise ValueError(
            f"dataset_hash mismatch for holdout {in_path}: "
            f"expected {expected_dataset_hash}, got {artifact.get('dataset_hash')}"
        )
    n_samples = int(expected_n_samples) if expected_n_samples is not None else int(artifact["n_samples"])
    verify_holdout_split(artifact, n_samples)
    return artifact


def evaluate_with_holdout_60_20_20(
    df: pd.DataFrame,
    model_factory,
    feature_cols: Sequence[str],
    holdout_artifact: Dict[str, Any],
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    inner_n_folds: int = 5,
    seed: int = 17,
    unlock_test: bool = False,
    refit_train_plus_val: bool = True,
) -> Dict[str, Any]:
    from .metrics import METRIC_ID, harrell_c_index

    verify_holdout_split(holdout_artifact, len(df))
    y_event = df[event_col].to_numpy(dtype=int)
    y_time = df[time_col].to_numpy(dtype=float)
    X = df.loc[:, list(feature_cols)]

    train_idx = np.asarray(holdout_artifact["train_indices"], dtype=int)
    val_idx = np.asarray(holdout_artifact["val_indices"], dtype=int)
    test_idx = np.asarray(holdout_artifact["test_indices"], dtype=int)

    inner_labels, _ = build_stratification_labels(
        y_time[train_idx],
        y_event[train_idx],
        n_folds=inner_n_folds,
        max_time_bins=4,
    )
    skf = StratifiedKFold(n_splits=inner_n_folds, shuffle=True, random_state=int(seed))
    inner_scores: List[float] = []
    backends_seen = set()

    for rel_tr, rel_va in skf.split(train_idx, inner_labels):
        tr = train_idx[rel_tr]
        va = train_idx[rel_va]
        m = model_factory()
        m.fit(X.iloc[tr], y_time[tr], y_event[tr])
        backends_seen.add(str(getattr(m, "backend_", type(m).__name__)))
        preds = np.asarray(m.predict(X.iloc[va]), dtype=float)
        inner_scores.append(harrell_c_index(y_time[va], y_event[va], preds))

    m_val = model_factory()
    m_val.fit(X.iloc[train_idx], y_time[train_idx], y_event[train_idx])
    backends_seen.add(str(getattr(m_val, "backend_", type(m_val).__name__)))
    val_preds = np.asarray(m_val.predict(X.iloc[val_idx]), dtype=float)
    val_c = harrell_c_index(y_time[val_idx], y_event[val_idx], val_preds)

    holdout_test_c: Optional[float] = None
    test_locked = not bool(unlock_test)
    if unlock_test:
        fit_idx = np.concatenate([train_idx, val_idx]) if refit_train_plus_val else train_idx
        m_test = model_factory()
        m_test.fit(X.iloc[fit_idx], y_time[fit_idx], y_event[fit_idx])
        backends_seen.add(str(getattr(m_test, "backend_", type(m_test).__name__)))
        test_preds = np.asarray(m_test.predict(X.iloc[test_idx]), dtype=float)
        holdout_test_c = harrell_c_index(y_time[test_idx], y_event[test_idx], test_preds)

    return {
        "metric_id": METRIC_ID,
        "split_id": holdout_artifact["split_id"],
        "is_internal_holdout": bool(holdout_artifact.get("is_internal_holdout", True)),
        "backends_executed": sorted(backends_seen),
        "train_cv_mean": float(np.mean(inner_scores)),
        "train_cv_std": float(np.std(inner_scores, ddof=0)),
        "train_cv_scores": inner_scores,
        "val_c_registry": float(val_c),
        "test_locked": test_locked,
        "holdout_test_c_registry": holdout_test_c,
        "counts": holdout_artifact["counts"],
        "events": holdout_artifact["events"],
        "c_trial": None,
        "official_score": None,
    }
