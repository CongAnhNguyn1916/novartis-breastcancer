import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "2"

import numpy as np
import pandas as pd

from src.data.paths import compute_dataset_hash, resolve_data_dir
from src.features.clinical_views import extract_v1_full_view
from src.features.pipeline import build_v2_feature_matrix
from src.models.registry import RegistryExpertModel
from src.models.trial import RobustExpertModel
from src.models.v5_experts import V5RegistryExpertModel, V5TrialExpertModel
from src.tracking.registry import ExperimentTracker, compute_config_hash
from src.validation.metrics import METRIC_ID, harrell_c_index
from src.validation.splits import (
    create_fixed_splits,
    create_holdout_split_60_20_20,
    load_holdout_split,
    load_splits,
    save_holdout_split,
    save_splits,
)


def _git_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _simulate_trial_protocol_shift(X_val: pd.DataFrame, seed: int = 17) -> pd.DataFrame:
    out = X_val.copy()
    for col in out.columns:
        if col.startswith("CMATC_"):
            out[col] = 0.0
        elif col.startswith(("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_")):
            out[col] = np.nan
        elif col in ("ECG_QRSINTERV_mean", "ECG_PRINTERV_mean", "ECG_QTCFTIME_max"):
            out[col] = np.nan
    rng = np.random.default_rng(seed)
    aux_cols = [c for c in out.columns if c.startswith(("VS_", "QS1_", "QS2_", "ECG_"))]
    if aux_cols:
        arr = out.loc[:, aux_cols].to_numpy(dtype=np.float64, copy=True)
        drop_mask = rng.uniform(size=arr.shape) < 0.20
        arr[drop_mask] = np.nan
        out.loc[:, aux_cols] = arr
    return out


def _eval_split_suite(
    X_full: pd.DataFrame,
    y_time: np.ndarray,
    y_event: np.ndarray,
    split_artifact: dict,
):
    reg_folds = []
    tri_folds = []
    reg_oof = {}
    tri_oof = {}
    reg_backends = set()
    tri_backends = set()

    for seed_str in sorted(split_artifact["folds"].keys(), key=lambda s: int(s)):
        seed_int = int(seed_str)
        oof_r = np.full(len(X_full), np.nan, dtype=np.float64)
        oof_t = np.full(len(X_full), np.nan, dtype=np.float64)
        for fold in split_artifact["folds"][seed_str]:
            f_idx = int(fold["fold"])
            ti = fold["train_indices"]
            vi = fold["val_indices"]

            m_reg = V5RegistryExpertModel(random_state=17, use_schema_preprocessor=True)
            m_reg.fit(X_full.iloc[ti], y_time[ti], y_event[ti])
            p_reg = m_reg.predict(X_full.iloc[vi])
            c_reg = float(harrell_c_index(y_time[vi], y_event[vi], p_reg))
            oof_r[vi] = p_reg
            reg_backends.add(m_reg.backend_)
            reg_folds.append(
                {
                    "seed": seed_int,
                    "fold": f_idx,
                    "c_registry": c_reg,
                    "n_val": len(vi),
                    "n_events": int(np.sum(y_event[vi])),
                }
            )

            m_tri = V5TrialExpertModel(random_state=17, use_schema_preprocessor=True)
            m_tri.fit(X_full.iloc[ti], y_time[ti], y_event[ti])
            p_tri = m_tri.predict(X_full.iloc[vi])
            c_tri = float(harrell_c_index(y_time[vi], y_event[vi], p_tri))
            oof_t[vi] = p_tri
            tri_backends.add(m_tri.backend_)
            tri_folds.append(
                {
                    "seed": seed_int,
                    "fold": f_idx,
                    "c_registry": c_tri,
                    "n_val": len(vi),
                    "n_events": int(np.sum(y_event[vi])),
                }
            )
        reg_oof[seed_int] = oof_r
        tri_oof[seed_int] = oof_t

    reg_vals = np.array([r["c_registry"] for r in reg_folds], dtype=np.float64)
    tri_vals = np.array([r["c_registry"] for r in tri_folds], dtype=np.float64)
    return {
        "registry": {
            "mean": float(np.mean(reg_vals)),
            "std": float(np.std(reg_vals, ddof=0)),
            "folds": reg_folds,
            "oof": reg_oof,
            "backend": ";".join(sorted(reg_backends)),
        },
        "trial": {
            "mean": float(np.mean(tri_vals)),
            "std": float(np.std(tri_vals, ddof=0)),
            "folds": tri_folds,
            "oof": tri_oof,
            "backend": ";".join(sorted(tri_backends)),
        },
    }


def main() -> int:
    t0 = time.monotonic()
    data_dir = resolve_data_dir()
    train_raw = pd.read_csv(data_dir / "train.csv")
    dataset_hash = compute_dataset_hash(data_dir)
    code_ver = _git_sha()

    df_full, cols_full, _ = build_v2_feature_matrix(
        main_df=train_raw,
        aux_dir=data_dir / "train",
        blocks=("main", "vs", "ecog", "ecg", "qs", "prior"),
        include_process=False,
        drop_ae_block=False,
    )
    X_full = df_full.loc[:, cols_full]
    y_time = df_full["PROGRESSDAY"].to_numpy(dtype=np.float64)
    y_event = df_full["PROGRESS"].to_numpy(dtype=np.int64)

    split_path = PROJECT_ROOT / "experiments" / "private" / "splits" / "fixed_v2.json"
    if split_path.is_file():
        fixed_splits = load_splits(split_path, expected_dataset_hash=dataset_hash, expected_n_samples=len(df_full))
    else:
        fixed_splits = create_fixed_splits(df_full, n_folds=5, seeds=(17, 43, 71), dataset_hash=dataset_hash)
        save_splits(fixed_splits, split_path)

    print("stage=fixed_v2 start", flush=True)
    fixed_res = _eval_split_suite(X_full, y_time, y_event, fixed_splits)
    print(f"stage=fixed_v2 done elapsed={time.monotonic()-t0:.1f}s", flush=True)

    extra_seeds = (101, 211, 307)
    extra_splits = create_fixed_splits(df_full, n_folds=5, seeds=extra_seeds, dataset_hash=dataset_hash)
    extra_res = _eval_split_suite(X_full, y_time, y_event, extra_splits)
    print(f"stage=extra_seeds done elapsed={time.monotonic()-t0:.1f}s", flush=True)

    s17_folds = fixed_splits["folds"]["17"]
    v1_shift_scores = []
    v5_shift_scores = []
    v5_trans_scores = []
    X_v1_all = extract_v1_full_view(X_full)
    for fold in s17_folds:
        ti, vi = fold["train_indices"], fold["val_indices"]
        X_val_shifted = _simulate_trial_protocol_shift(X_full.iloc[vi], seed=17 + int(fold["fold"]))
        X_v1_val_shifted = extract_v1_full_view(X_val_shifted)

        m_v1_rob = RobustExpertModel(random_state=17, use_schema_preprocessor=True)
        m_v1_rob.fit(X_v1_all.iloc[ti], y_time[ti], y_event[ti])
        v1_shift_scores.append(float(harrell_c_index(y_time[vi], y_event[vi], m_v1_rob.predict(X_v1_val_shifted))))

        m_v5_static = V5TrialExpertModel(random_state=17, use_schema_preprocessor=True)
        m_v5_static.fit(X_full.iloc[ti], y_time[ti], y_event[ti], X_target_domain=None)
        v5_shift_scores.append(float(harrell_c_index(y_time[vi], y_event[vi], m_v5_static.predict(X_val_shifted))))

        m_v5_trans = V5TrialExpertModel(random_state=17, use_schema_preprocessor=True)
        m_v5_trans.fit(X_full.iloc[ti], y_time[ti], y_event[ti], X_target_domain=X_val_shifted)
        v5_trans_scores.append(float(harrell_c_index(y_time[vi], y_event[vi], m_v5_trans.predict(X_val_shifted))))

    holdout_path = PROJECT_ROOT / "experiments" / "private" / "splits" / "holdout_60_20_20.json"
    if holdout_path.is_file():
        holdout = load_holdout_split(holdout_path, expected_dataset_hash=dataset_hash, expected_n_samples=len(df_full))
    else:
        holdout = create_holdout_split_60_20_20(df_full, seed=17, max_time_bins=4, dataset_hash=dataset_hash)
        save_holdout_split(holdout, holdout_path)

    hti, hvi, htei = holdout["train_indices"], holdout["val_indices"], holdout["test_indices"]
    htvi = sorted(hti + hvi)
    v1_val = float(
        harrell_c_index(
            y_time[hvi],
            y_event[hvi],
            RegistryExpertModel(random_state=17).fit(X_v1_all.iloc[hti], y_time[hti], y_event[hti]).predict(X_v1_all.iloc[hvi]),
        )
    )
    v5_val = float(
        harrell_c_index(
            y_time[hvi],
            y_event[hvi],
            V5RegistryExpertModel(random_state=17).fit(X_full.iloc[hti], y_time[hti], y_event[hti]).predict(X_full.iloc[hvi]),
        )
    )
    v1_test = float(
        harrell_c_index(
            y_time[htei],
            y_event[htei],
            RegistryExpertModel(random_state=17).fit(X_v1_all.iloc[htvi], y_time[htvi], y_event[htvi]).predict(X_v1_all.iloc[htei]),
        )
    )
    v5_test = float(
        harrell_c_index(
            y_time[htei],
            y_event[htei],
            V5RegistryExpertModel(random_state=17).fit(X_full.iloc[htvi], y_time[htvi], y_event[htvi]).predict(X_full.iloc[htei]),
        )
    )

    total_runtime = float(time.monotonic() - t0)
    tracker = ExperimentTracker(PROJECT_ROOT / "experiments")
    runs_to_log = [
        ("V5-H33-registry-expert", "v5_registry_expert", fixed_splits["split_id"], [17, 43, 71], fixed_res["registry"]),
        ("V5-H33-trial-expert", "v5_trial_expert", fixed_splits["split_id"], [17, 43, 71], fixed_res["trial"]),
        ("V5-H34-registry-extra-seeds", "v5_registry_expert", "extra_locked_seeds", [101, 211, 307], extra_res["registry"]),
        ("V5-H34-trial-extra-seeds", "v5_trial_expert", "extra_locked_seeds", [101, 211, 307], extra_res["trial"]),
    ]
    for run_id, model_name, split_id_val, seed_list, res_obj in runs_to_log:
        cfg = {
            "model": model_name,
            "pipeline": "V5_multiview_domain_aligned",
            "split_id": split_id_val,
            "seeds": seed_list,
            "metric_id": METRIC_ID,
        }
        tracker.record_run(
            run_record={
                "run_id": run_id,
                "dataset_hash": dataset_hash,
                "split_id": split_id_val,
                "config_hash": compute_config_hash(cfg),
                "code_version": code_ver,
                "model": model_name,
                "backend": res_obj["backend"],
                "metric_id": METRIC_ID,
                "seeds": seed_list,
                "n_folds": 5,
                "n_features": len(cols_full),
                "c_registry": res_obj["mean"],
                "c_registry_std": res_obj["std"],
                "c_trial": None,
                "official_score": None,
                "runtime_sec": round(total_runtime, 4),
                "state": "completed",
                "config": cfg,
            },
            fold_records=res_obj["folds"],
            oof_by_seed=res_obj["oof"],
        )
    tracker.rebuild_cv_results_from_registry()

    summary = {
        "fixed_v2": {
            "v5_registry_mean": round(fixed_res["registry"]["mean"], 6),
            "v5_registry_std": round(fixed_res["registry"]["std"], 6),
            "v5_trial_mean": round(fixed_res["trial"]["mean"], 6),
            "v5_trial_std": round(fixed_res["trial"]["std"], 6),
        },
        "extra_locked_seeds": {
            "seeds": [101, 211, 307],
            "v5_registry_mean": round(extra_res["registry"]["mean"], 6),
            "v5_registry_std": round(extra_res["registry"]["std"], 6),
            "v5_trial_mean": round(extra_res["trial"]["mean"], 6),
            "v5_trial_std": round(extra_res["trial"]["std"], 6),
        },
        "protocol_shift_stress_s17": {
            "v1_robust_expert_mean": round(float(np.mean(v1_shift_scores)), 6),
            "v5_trial_static_mean": round(float(np.mean(v5_shift_scores)), 6),
            "v5_trial_transductive_mean": round(float(np.mean(v5_trans_scores)), 6),
            "gain_transductive_vs_v1": round(float(np.mean(v5_trans_scores) - np.mean(v1_shift_scores)), 6),
        },
        "holdout_60_20_20": {
            "v1_val_c": round(v1_val, 6),
            "v5_val_c": round(v5_val, 6),
            "v1_test_c": round(v1_test, 6),
            "v5_test_c": round(v5_test, 6),
            "is_internal_holdout": True,
        },
        "c_trial": None,
        "official_score": None,
        "elapsed_sec": round(total_runtime, 2),
    }
    out_report = PROJECT_ROOT / "experiments" / "private" / "v5_benchmark_report.json"
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
