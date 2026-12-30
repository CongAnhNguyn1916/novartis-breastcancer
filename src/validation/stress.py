from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .metrics import harrell_c_index_with_counts
from .splits import verify_splits


def _select_seed_folds(
    split_artifact: Dict[str, Any],
    seed: Optional[int] = None,
) -> Tuple[int, List[Dict[str, Any]]]:
    active_seed = int(seed) if seed is not None else int(split_artifact["seeds"][0])
    key = str(active_seed)
    if key not in split_artifact["folds"]:
        raise ValueError(f"seed {active_seed} not found in split_artifact")
    return active_seed, split_artifact["folds"][key]


def evaluate_missing_block_stress(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    block_map: Dict[str, List[str]],
    model_factory: Callable[[], Any],
    split_artifact: Dict[str, Any],
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    seed: Optional[int] = None,
    random_drop_rate: float = 0.2,
    random_state: int = 17,
) -> Dict[str, Any]:
    verify_splits(split_artifact, len(df))
    active_seed, seed_folds = _select_seed_folds(split_artifact, seed=seed)
    y_event = df[event_col].to_numpy(dtype=np.int64)
    y_time = df[time_col].to_numpy(dtype=np.float64)
    feat_list = list(feature_cols)
    feat_set = set(feat_list)
    X = df.loc[:, feat_list]

    maskable_blocks: Dict[str, List[str]] = {
        blk: [c for c in cols if c in feat_set]
        for blk, cols in block_map.items()
        if blk != "main" and any(c in feat_set for c in cols)
    }

    clean_scores: List[float] = []
    scenario_scores: Dict[str, List[float]] = {
        f"missing_block:{blk}": [] for blk in maskable_blocks
    }
    scenario_scores[f"random_drop_{int(round(random_drop_rate * 100))}pct"] = []
    rng = np.random.default_rng(random_state)

    for fold_entry in seed_folds:
        train_idx = np.asarray(fold_entry["train_indices"], dtype=int)
        val_idx = np.asarray(fold_entry["val_indices"], dtype=int)
        model = model_factory()
        model.fit(X.iloc[train_idx], y_time[train_idx], y_event[train_idx])

        X_val_clean = X.iloc[val_idx]
        clean_preds = np.asarray(model.predict(X_val_clean), dtype=np.float64)
        clean_c, _, _ = harrell_c_index_with_counts(y_time[val_idx], y_event[val_idx], clean_preds)
        clean_scores.append(clean_c)

        for blk, cols in maskable_blocks.items():
            X_masked = X_val_clean.astype(np.float64, copy=True)
            X_masked.loc[:, cols] = np.nan
            preds = np.asarray(model.predict(X_masked), dtype=np.float64)
            c_val, _, _ = harrell_c_index_with_counts(y_time[val_idx], y_event[val_idx], preds)
            scenario_scores[f"missing_block:{blk}"].append(c_val)

        drop_name = f"random_drop_{int(round(random_drop_rate * 100))}pct"
        X_rand = X_val_clean.copy()
        drop_mask = rng.uniform(size=X_rand.shape) < float(random_drop_rate)
        arr = X_rand.to_numpy(dtype=np.float64, copy=True)
        arr[drop_mask] = np.nan
        X_rand = pd.DataFrame(arr, index=X_val_clean.index, columns=X_val_clean.columns)
        rand_preds = np.asarray(model.predict(X_rand), dtype=np.float64)
        c_rand, _, _ = harrell_c_index_with_counts(y_time[val_idx], y_event[val_idx], rand_preds)
        scenario_scores[drop_name].append(c_rand)

    base_mean = float(np.mean(clean_scores))
    scenarios: Dict[str, Dict[str, Any]] = {}
    for name, vals in scenario_scores.items():
        mean_val = float(np.mean(vals))
        scenarios[name] = {
            "c_index": mean_val,
            "drop": float(base_mean - mean_val),
            "n_folds": len(vals),
        }

    return {
        "seed": active_seed,
        "c_registry_base": base_mean,
        "scenarios": scenarios,
        "note": "missingness stress test only; not a direct measure of Trial domain",
    }


def evaluate_selection_slice_stress(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    model_factory: Callable[[], Any],
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    min_slice_size: int = 40,
) -> Dict[str, Any]:
    y_event = df[event_col].to_numpy(dtype=np.int64)
    y_time = df[time_col].to_numpy(dtype=np.float64)
    feat_list = list(feature_cols)
    X = df.loc[:, feat_list]

    slices: List[Tuple[str, np.ndarray]] = []
    if "AGEGROUP" in df.columns:
        for grp_val in sorted(df["AGEGROUP"].dropna().unique().tolist()):
            mask = (df["AGEGROUP"] == grp_val).to_numpy()
            if int(np.sum(mask)) >= min_slice_size and int(np.sum(~mask)) >= min_slice_size:
                slices.append((f"agegroup_{grp_val}", mask))

    miss_rate = X.isna().mean(axis=1).to_numpy(dtype=np.float64)
    if float(np.std(miss_rate)) > 1e-12:
        try:
            bins = pd.qcut(miss_rate, q=3, labels=False, duplicates="drop")
            bin_arr = np.asarray(bins, dtype=int)
            for b in sorted(np.unique(bin_arr).tolist()):
                mask = bin_arr == b
                if int(np.sum(mask)) >= min_slice_size and int(np.sum(~mask)) >= min_slice_size:
                    slices.append((f"completeness_bin_{b}", mask))
        except ValueError:
            pass

    results: Dict[str, Dict[str, Any]] = {}
    for slice_name, val_mask in slices:
        train_mask = ~val_mask
        model = model_factory()
        model.fit(X.iloc[train_mask], y_time[train_mask], y_event[train_mask])
        preds = np.asarray(model.predict(X.iloc[val_mask]), dtype=np.float64)
        n_patients = int(np.sum(val_mask))
        n_events = int(np.sum(y_event[val_mask] == 1))
        try:
            c_val, n_pairs, _ = harrell_c_index_with_counts(
                y_time[val_mask], y_event[val_mask], preds
            )
            results[slice_name] = {
                "c_index": c_val,
                "n_patients": n_patients,
                "n_events": n_events,
                "n_pairs": int(n_pairs),
            }
        except ValueError:
            results[slice_name] = {
                "c_index": None,
                "n_patients": n_patients,
                "n_events": n_events,
                "n_pairs": 0,
            }

    return {
        "slices": results,
        "note": "selection slice stress test; not Trial domain",
    }


def evaluate_measurement_noise_stress(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    model_factory: Callable[[], Any],
    split_artifact: Dict[str, Any],
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    seed: Optional[int] = None,
    noise_levels: Sequence[float] = (0.15, 0.30),
    random_state: int = 17,
) -> Dict[str, Any]:
    verify_splits(split_artifact, len(df))
    active_seed, seed_folds = _select_seed_folds(split_artifact, seed=seed)
    y_event = df[event_col].to_numpy(dtype=np.int64)
    y_time = df[time_col].to_numpy(dtype=np.float64)
    feat_list = list(feature_cols)
    X = df.loc[:, feat_list]

    clean_scores: List[float] = []
    noisy_scores: Dict[str, List[float]] = {f"noise_sigma_{lvl:.2f}": [] for lvl in noise_levels}
    rng = np.random.default_rng(random_state)

    for fold_entry in seed_folds:
        train_idx = np.asarray(fold_entry["train_indices"], dtype=int)
        val_idx = np.asarray(fold_entry["val_indices"], dtype=int)
        X_tr = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        model = model_factory()
        model.fit(X_tr, y_time[train_idx], y_event[train_idx])
        clean_preds = np.asarray(model.predict(X_val), dtype=np.float64)
        clean_c, _, _ = harrell_c_index_with_counts(y_time[val_idx], y_event[val_idx], clean_preds)
        clean_scores.append(clean_c)

        cont_cols: List[str] = []
        cont_stds: List[float] = []
        for col in feat_list:
            vals = X_tr[col].dropna().to_numpy(dtype=np.float64)
            if vals.size < 2:
                continue
            uniq = np.unique(vals)
            if uniq.size <= 2:
                continue
            std = float(np.std(vals))
            if np.isfinite(std) and std > 1e-12:
                cont_cols.append(col)
                cont_stds.append(std)

        std_vec = np.asarray(cont_stds, dtype=np.float64)
        for lvl in noise_levels:
            key = f"noise_sigma_{lvl:.2f}"
            X_noisy = X_val.astype(np.float64, copy=True)
            if cont_cols:
                noise = rng.normal(
                    loc=0.0,
                    scale=float(lvl) * std_vec,
                    size=(len(X_val), len(cont_cols)),
                )
                base_vals = X_noisy.loc[:, cont_cols].to_numpy(dtype=np.float64, copy=True)
                finite = np.isfinite(base_vals)
                base_vals[finite] = base_vals[finite] + noise[finite]
                for idx_c, col_c in enumerate(cont_cols):
                    X_noisy[col_c] = base_vals[:, idx_c]
            preds = np.asarray(model.predict(X_noisy), dtype=np.float64)
            c_noisy, _, _ = harrell_c_index_with_counts(y_time[val_idx], y_event[val_idx], preds)
            noisy_scores[key].append(c_noisy)

    base_mean = float(np.mean(clean_scores))
    scenarios: Dict[str, Dict[str, Any]] = {}
    for key, vals in noisy_scores.items():
        mean_val = float(np.mean(vals))
        scenarios[key] = {
            "c_index": mean_val,
            "drop": float(base_mean - mean_val),
            "n_folds": len(vals),
        }

    return {
        "seed": active_seed,
        "c_registry_base": base_mean,
        "scenarios": scenarios,
        "note": "continuous measurement noise stress test; not Trial domain",
    }


def run_stress_suite(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    block_map: Dict[str, List[str]],
    model_factory: Callable[[], Any],
    split_artifact: Dict[str, Any],
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    seed: Optional[int] = None,
    min_slice_size: int = 40,
) -> Dict[str, Any]:
    missing_res = evaluate_missing_block_stress(
        df=df,
        feature_cols=feature_cols,
        block_map=block_map,
        model_factory=model_factory,
        split_artifact=split_artifact,
        event_col=event_col,
        time_col=time_col,
        seed=seed,
    )
    noise_res = evaluate_measurement_noise_stress(
        df=df,
        feature_cols=feature_cols,
        model_factory=model_factory,
        split_artifact=split_artifact,
        event_col=event_col,
        time_col=time_col,
        seed=seed,
    )
    slice_res = evaluate_selection_slice_stress(
        df=df,
        feature_cols=feature_cols,
        model_factory=model_factory,
        event_col=event_col,
        time_col=time_col,
        min_slice_size=min_slice_size,
    )

    stress_scores: List[float] = []
    drops: List[float] = []
    for block_res in (missing_res, noise_res):
        for sc in block_res["scenarios"].values():
            stress_scores.append(float(sc["c_index"]))
            drops.append(float(sc["drop"]))

    return {
        "c_registry_base": missing_res["c_registry_base"],
        "mean_stress_c": float(np.mean(stress_scores)) if stress_scores else None,
        "worst_drop": float(np.max(drops)) if drops else None,
        "c_trial": None,
        "official_score": None,
        "missing_block": missing_res,
        "measurement_noise": noise_res,
        "selection_slices": slice_res,
        "note": "proxy stress tests only; never interpret as official Trial score",
    }
