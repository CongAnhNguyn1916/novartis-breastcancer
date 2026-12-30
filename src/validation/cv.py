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
    backends_seen = set()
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
            backends_seen.add(str(getattr(model, "backend_", type(model).__name__)))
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
        "backends_executed": sorted(backends_seen),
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


def nested_cv_evaluate(
    df: pd.DataFrame,
    model_factories: Dict[str, Callable[[], Any]],
    feature_cols: Sequence[str],
    split_artifact: Dict[str, Any],
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    inner_n_folds: int = 3,
    weight_step: float = 0.1,
    inner_model_factories: Optional[Dict[str, Callable[[], Any]]] = None,
) -> Dict[str, Any]:
    from sklearn.model_selection import StratifiedKFold
    from src.ensemble.blender import rank_average
    from src.ensemble.optimize import optimize_rank_blend_weights
    from .splits import build_stratification_labels

    verify_splits(split_artifact, len(df))
    y_event = df[event_col].to_numpy(dtype=np.int64)
    y_time = df[time_col].to_numpy(dtype=np.float64)
    X = df.loc[:, list(feature_cols)]

    model_names = list(model_factories.keys())
    if not model_names:
        raise ValueError("model_factories must not be empty")

    all_keys = model_names + ["equal_blend", "nested_opt_blend"]
    scores_by_key: Dict[str, List[float]] = {k: [] for k in all_keys}
    oof_by_key: Dict[str, Dict[int, np.ndarray]] = {
        k: {int(s): np.full(len(df), np.nan, dtype=np.float64) for s in split_artifact["seeds"]}
        for k in all_keys
    }
    chosen_weights_log: List[Dict[str, Any]] = []
    backends_by_model: Dict[str, set] = {name: set() for name in model_names}
    fold_records_by_key: Dict[str, List[Dict[str, Any]]] = {k: [] for k in all_keys}

    for seed in split_artifact["seeds"]:
        seed_int = int(seed)
        for fold_entry in split_artifact["folds"][str(seed_int)]:
            fold_idx = int(fold_entry["fold"])
            train_idx = np.asarray(fold_entry["train_indices"], dtype=int)
            val_idx = np.asarray(fold_entry["val_indices"], dtype=int)

            inner_labels, _ = build_stratification_labels(
                y_time[train_idx],
                y_event[train_idx],
                n_folds=inner_n_folds,
                max_time_bins=3,
            )
            skf_inner = StratifiedKFold(
                n_splits=inner_n_folds,
                shuffle=True,
                random_state=seed_int * 100 + fold_idx,
            )

            inner_oofs: Dict[str, np.ndarray] = {
                name: np.full(len(train_idx), np.nan, dtype=np.float64)
                for name in model_names
            }
            inner_factories = inner_model_factories if inner_model_factories is not None else model_factories
            for in_tr_rel, in_va_rel in skf_inner.split(train_idx, inner_labels):
                in_tr = train_idx[in_tr_rel]
                in_va = train_idx[in_va_rel]
                for name in model_names:
                    m_in = inner_factories[name]()
                    m_in.fit(X.iloc[in_tr], y_time[in_tr], y_event[in_tr])
                    inner_oofs[name][in_va_rel] = np.asarray(
                        m_in.predict(X.iloc[in_va]), dtype=np.float64
                    )

            opt_res = optimize_rank_blend_weights(
                oof_list=[inner_oofs[name] for name in model_names],
                event_times=y_time[train_idx],
                event_observed=y_event[train_idx],
                step=weight_step,
            )
            best_w = opt_res["best_weights"]
            chosen_weights_log.append(
                {
                    "seed": seed_int,
                    "fold": fold_idx,
                    "weights": {name: float(w) for name, w in zip(model_names, best_w)},
                    "inner_best_c": opt_res["best_c"],
                    "inner_equal_c": opt_res["equal_c"],
                }
            )

            outer_preds: List[np.ndarray] = []
            for name in model_names:
                m_out = model_factories[name]()
                m_out.fit(X.iloc[train_idx], y_time[train_idx], y_event[train_idx])
                backends_by_model[name].add(str(getattr(m_out, "backend_", type(m_out).__name__)))
                p_val = np.asarray(m_out.predict(X.iloc[val_idx]), dtype=np.float64)
                outer_preds.append(p_val)
                c_val = harrell_c_index(y_time[val_idx], y_event[val_idx], p_val)
                scores_by_key[name].append(c_val)
                oof_by_key[name][seed_int][val_idx] = p_val
                fold_records_by_key[name].append(
                    {
                        "seed": seed_int,
                        "fold": fold_idx,
                        "c_registry": c_val,
                        "n_val": int(len(val_idx)),
                        "n_events": int(np.sum(y_event[val_idx] == 1)),
                        "n_pairs": "",
                        "runtime_sec": "",
                    }
                )

            eq_pred = rank_average(outer_preds)
            opt_pred = rank_average(outer_preds, weights=best_w)
            c_eq = harrell_c_index(y_time[val_idx], y_event[val_idx], eq_pred)
            c_opt = harrell_c_index(y_time[val_idx], y_event[val_idx], opt_pred)
            scores_by_key["equal_blend"].append(c_eq)
            scores_by_key["nested_opt_blend"].append(c_opt)
            oof_by_key["equal_blend"][seed_int][val_idx] = eq_pred
            oof_by_key["nested_opt_blend"][seed_int][val_idx] = opt_pred
            for k_b, c_b in (("equal_blend", c_eq), ("nested_opt_blend", c_opt)):
                fold_records_by_key[k_b].append(
                    {
                        "seed": seed_int,
                        "fold": fold_idx,
                        "c_registry": c_b,
                        "n_val": int(len(val_idx)),
                        "n_events": int(np.sum(y_event[val_idx] == 1)),
                        "n_pairs": "",
                        "runtime_sec": "",
                    }
                )

    summary: Dict[str, Dict[str, float]] = {}
    for key in all_keys:
        vals = scores_by_key[key]
        summary[key] = {
            "c_registry_mean": float(np.mean(vals)),
            "c_registry_std": float(np.std(vals, ddof=0)),
        }

    return {
        "metric_id": METRIC_ID,
        "split_id": split_artifact.get("split_id", "fixed_v2"),
        "model_names": model_names,
        "backends_executed": {k: sorted(v) for k, v in backends_by_model.items()},
        "summary": summary,
        "fold_scores": scores_by_key,
        "fold_records": fold_records_by_key,
        "oof_by_seed": oof_by_key,
        "chosen_weights": chosen_weights_log,
        "c_trial": None,
        "official_score": None,
    }
