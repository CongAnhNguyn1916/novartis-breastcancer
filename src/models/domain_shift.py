from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


DEFAULT_PROTECTED_COLS = (
    "AGEGROUP",
    "MENOSTAT",
    "STAGEINIT",
    "STAGEBSL",
    "HISTGRAD",
    "RECSTATUS1",
    "RECSTATUS2",
    "RECSTATUS3",
    "METALOC4",
    "fe_dfi_log",
    "fe_denovo",
    "fe_n_metaloc",
    "fe_prior_recency",
    "fe_any_priormed",
    "fe_therapy_total",
)

DEFAULT_SHIFT_COVARIATES = (
    "AGEGROUP",
    "MENOSTAT",
    "STAGEINIT",
    "STAGEBSL",
    "HISTGRAD",
    "ECOG_ECOG_first",
    "ECOG_ECOG_max",
    "fe_n_metaloc",
    "fe_any_priormed",
)


def screen_shifted_trial_columns(
    X_train_view: pd.DataFrame,
    X_trial_view: Optional[pd.DataFrame],
    protected_cols: Sequence[str] = DEFAULT_PROTECTED_COLS,
    min_trial_rows: int = 30,
    max_trial_missing_jump: float = 0.65,
    max_univariate_auc: float = 0.92,
) -> Tuple[List[str], List[str], Dict[str, Any]]:
    all_cols = list(X_train_view.columns)
    if X_trial_view is None or len(X_trial_view) < int(min_trial_rows):
        return all_cols, [], {"screened": False, "n_trial_rows": 0 if X_trial_view is None else int(len(X_trial_view))}

    protected = set(protected_cols)
    kept: List[str] = []
    dropped: List[str] = []
    reasons: Dict[str, str] = {}

    y_dom = np.concatenate(
        [
            np.zeros(len(X_train_view), dtype=np.int64),
            np.ones(len(X_trial_view), dtype=np.int64),
        ]
    )

    for col in all_cols:
        if col in protected or col not in X_trial_view.columns:
            kept.append(col)
            continue

        s_tr = pd.to_numeric(X_train_view[col], errors="coerce")
        s_te = pd.to_numeric(X_trial_view[col], errors="coerce")
        tr_miss = float(s_tr.isna().mean())
        te_miss = float(s_te.isna().mean())

        if te_miss > 0.95 and (te_miss - tr_miss) > float(max_trial_missing_jump):
            dropped.append(col)
            reasons[col] = f"missing_collapse(train={tr_miss:.2f},trial={te_miss:.2f})"
            continue

        med = float(s_tr.median()) if s_tr.notna().any() else 0.0
        v_all = np.concatenate([s_tr.fillna(med).to_numpy(dtype=np.float64), s_te.fillna(med).to_numpy(dtype=np.float64)])
        if np.nanstd(v_all) > 1e-12:
            auc = float(roc_auc_score(y_dom, v_all))
            sym_auc = max(auc, 1.0 - auc)
            if sym_auc > float(max_univariate_auc):
                dropped.append(col)
                reasons[col] = f"univariate_shift_auc({sym_auc:.3f})"
                continue

        kept.append(col)

    if not kept:
        kept = all_cols
        dropped = []
        reasons = {}

    return kept, dropped, {
        "screened": True,
        "n_trial_rows": int(len(X_trial_view)),
        "n_kept": len(kept),
        "n_dropped": len(dropped),
        "reasons": reasons,
    }


def compute_trial_importance_weights(
    X_train_view: pd.DataFrame,
    X_trial_view: Optional[pd.DataFrame],
    cov_cols: Sequence[str] = DEFAULT_SHIFT_COVARIATES,
    min_trial_rows: int = 30,
    c_reg: float = 0.2,
    clip_bounds: Tuple[float, float] = (0.5, 2.5),
    random_state: int = 17,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    n_train = len(X_train_view)
    uniform = np.ones(n_train, dtype=np.float64)
    if X_trial_view is None or len(X_trial_view) < int(min_trial_rows) or n_train < 20:
        return uniform, {
            "active": False,
            "n_trial_rows": 0 if X_trial_view is None else int(len(X_trial_view)),
            "effective_sample_size": float(n_train),
        }

    usable = [
        c
        for c in cov_cols
        if c in X_train_view.columns
        and c in X_trial_view.columns
        and pd.to_numeric(X_train_view[c], errors="coerce").notna().sum() >= 10
    ]
    if not usable:
        return uniform, {
            "active": False,
            "n_trial_rows": int(len(X_trial_view)),
            "effective_sample_size": float(n_train),
        }

    tr_df = X_train_view[usable].apply(pd.to_numeric, errors="coerce")
    te_df = X_trial_view[usable].apply(pd.to_numeric, errors="coerce")
    medians = tr_df.median().fillna(0.0)
    tr_mat = tr_df.fillna(medians).to_numpy(dtype=np.float64)
    te_mat = te_df.fillna(medians).to_numpy(dtype=np.float64)

    means = tr_mat.mean(axis=0)
    stds = np.where(tr_mat.std(axis=0) > 1e-8, tr_mat.std(axis=0), 1.0)
    tr_z = np.clip((tr_mat - means) / stds, -6.0, 6.0)
    te_z = np.clip((te_mat - means) / stds, -6.0, 6.0)

    X_all = np.vstack([tr_z, te_z])
    y_all = np.concatenate(
        [
            np.zeros(n_train, dtype=np.int64),
            np.ones(len(te_z), dtype=np.int64),
        ]
    )

    n_splits = min(5, n_train // 4, len(te_z) // 4)
    if n_splits < 2:
        return uniform, {
            "active": False,
            "n_trial_rows": int(len(X_trial_view)),
            "effective_sample_size": float(n_train),
        }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(random_state))
    oof_probs = np.full(len(y_all), 0.5, dtype=np.float64)
    for fit_idx, val_idx in skf.split(X_all, y_all):
        clf = LogisticRegression(C=float(c_reg), max_iter=300, random_state=int(random_state))
        clf.fit(X_all[fit_idx], y_all[fit_idx])
        oof_probs[val_idx] = clf.predict_proba(X_all[val_idx])[:, 1]

    oof_auc = float(roc_auc_score(y_all, oof_probs))
    p_tr = np.clip(oof_probs[:n_train], 0.02, 0.98)
    prior_odds = float(n_train) / max(float(len(te_z)), 1.0)
    raw_ratio = (p_tr / (1.0 - p_tr)) * prior_odds
    low, high = float(clip_bounds[0]), float(clip_bounds[1])
    clipped = np.clip(raw_ratio, low, high)
    weights = clipped / max(float(np.mean(clipped)), 1e-8)
    ess = float((np.sum(weights) ** 2) / max(float(np.sum(weights ** 2)), 1e-8))

    return weights, {
        "active": True,
        "n_trial_rows": int(len(X_trial_view)),
        "oof_domain_auc": round(oof_auc, 4),
        "weight_min": round(float(np.min(weights)), 4),
        "weight_max": round(float(np.max(weights)), 4),
        "effective_sample_size": round(ess, 1),
    }
