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
