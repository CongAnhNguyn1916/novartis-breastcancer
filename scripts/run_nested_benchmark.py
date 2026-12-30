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
from src.ensemble.blender import rank_average
from src.features.pipeline import build_v2_feature_matrix
from src.models.cox_ridge import CoxRidgeModel
from src.models.registry import RegistryExpertModel
from src.models.survival_forest import RandomSurvivalForestModel
from src.models.trial import RobustExpertModel
from src.models.xgb_aft import XGBAFTModel
from src.models.xgb_cox import XGBCoxModel
from src.tracking.registry import ExperimentTracker, compute_config_hash
from src.validation.bootstrap import paired_oof_bootstrap
from src.validation.cv import nested_cv_evaluate
from src.validation.metrics import harrell_c_index
from src.validation.splits import create_fixed_splits, load_splits
from src.validation.stress import run_stress_suite


def _git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _evaluate_extra_seeds(df: pd.DataFrame, feature_cols, split_artifact):
    y_event = df["PROGRESS"].to_numpy(dtype=np.int64)
    y_time = df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    X = df.loc[:, list(feature_cols)]

    keys = ("gbcox", "aft", "cox_l2", "rsf", "registry_blend", "equal_blend", "robust_blend")
    scores = {k: [] for k in keys}
    oofs = {
        k: {int(s): np.full(len(df), np.nan, dtype=np.float64) for s in split_artifact["seeds"]}
        for k in keys
    }
    fold_records = {k: [] for k in keys}

    for seed in split_artifact["seeds"]:
        seed_int = int(seed)
        for fold_entry in split_artifact["folds"][str(seed_int)]:
            fold_idx = int(fold_entry["fold"])
            tr = np.asarray(fold_entry["train_indices"], dtype=int)
            va = np.asarray(fold_entry["val_indices"], dtype=int)

            m_gb = XGBCoxModel(
                n_estimators=80, learning_rate=0.05, max_depth=2, l2_leaf=2.0, random_state=17
            ).fit(X.iloc[tr], y_time[tr], y_event[tr])
            m_aft = XGBAFTModel(l2=1.0, random_state=17).fit(X.iloc[tr], y_time[tr], y_event[tr])
            m_cox = CoxRidgeModel(l2=0.5, use_schema_preprocessor=True).fit(
                X.iloc[tr], y_time[tr], y_event[tr]
            )
            m_rsf = RandomSurvivalForestModel(
                n_estimators=60, max_depth=4, min_samples_leaf=20, random_state=17
            ).fit(X.iloc[tr], y_time[tr], y_event[tr])

            p_gb = m_gb.predict(X.iloc[va])
            p_aft = m_aft.predict(X.iloc[va])
            p_cox = m_cox.predict(X.iloc[va])
            p_rsf = m_rsf.predict(X.iloc[va])

            preds_map = {
                "gbcox": p_gb,
                "aft": p_aft,
                "cox_l2": p_cox,
                "rsf": p_rsf,
                "registry_blend": rank_average([p_gb, p_aft, p_cox], weights=(0.5, 0.3, 0.2)),
                "equal_blend": rank_average([p_gb, p_aft, p_rsf]),
                "robust_blend": rank_average([p_rsf, p_cox], weights=(0.6, 0.4)),
            }

            for k, p in preds_map.items():
                c_val = harrell_c_index(y_time[va], y_event[va], p)
                scores[k].append(c_val)
                oofs[k][seed_int][va] = p
                fold_records[k].append(
                    {
                        "seed": seed_int,
                        "fold": fold_idx,
                        "c_registry": c_val,
                        "n_val": int(len(va)),
                        "n_events": int(np.sum(y_event[va] == 1)),
                        "n_pairs": "",
                        "runtime_sec": "",
                    }
                )

    summary = {
        k: {
            "mean": float(np.mean(scores[k])),
            "std": float(np.std(scores[k], ddof=0)),
        }
        for k in keys
    }
    return summary, fold_records, oofs


def main() -> int:
    t0 = time.monotonic()
    data_dir = resolve_data_dir()
    train_raw = pd.read_csv(data_dir / "train.csv")
    df, feature_cols, block_map = build_v2_feature_matrix(
        main_df=train_raw,
        aux_dir=data_dir / "train",
        blocks=("main", "ecog", "prior"),
        include_process=False,
        drop_ae_block=True,
    )
    dataset_hash = compute_dataset_hash(data_dir)
    split_path = PROJECT_ROOT / "experiments" / "private" / "splits" / "fixed_v2.json"
    fixed_v2 = load_splits(
        split_path,
        expected_dataset_hash=dataset_hash,
        expected_n_samples=len(df),
    )

    inner_factories = {
        "gbcox": lambda: XGBCoxModel(
            n_estimators=30, learning_rate=0.08, max_depth=2, l2_leaf=2.0, random_state=17
        ),
        "aft": lambda: XGBAFTModel(l2=1.0, random_state=17),
        "rsf": lambda: RandomSurvivalForestModel(
            n_estimators=25, max_depth=4, min_samples_leaf=20, random_state=17
        ),
    }
    outer_factories = {
        "gbcox": lambda: XGBCoxModel(
            n_estimators=80, learning_rate=0.05, max_depth=2, l2_leaf=2.0, random_state=17
        ),
        "aft": lambda: XGBAFTModel(l2=1.0, random_state=17),
        "rsf": lambda: RandomSurvivalForestModel(
            n_estimators=60, max_depth=4, min_samples_leaf=20, random_state=17
        ),
    }

    print("stage=nested_cv start", flush=True)
    nested_res = nested_cv_evaluate(
        df=df,
        model_factories=outer_factories,
        inner_model_factories=inner_factories,
        feature_cols=feature_cols,
        split_artifact=fixed_v2,
        inner_n_folds=3,
        weight_step=0.1,
    )
    print(f"stage=nested_cv done elapsed={time.monotonic() - t0:.1f}s", flush=True)

    boot_eq_vs_gbcox = paired_oof_bootstrap(
        df=df,
        oof_by_seed_a=nested_res["oof_by_seed"]["equal_blend"],
        oof_by_seed_b=nested_res["oof_by_seed"]["gbcox"],
        split_artifact=fixed_v2,
        n_boot=250,
        seed=17,
    )
    boot_opt_vs_gbcox = paired_oof_bootstrap(
        df=df,
        oof_by_seed_a=nested_res["oof_by_seed"]["nested_opt_blend"],
        oof_by_seed_b=nested_res["oof_by_seed"]["gbcox"],
        split_artifact=fixed_v2,
        n_boot=250,
        seed=17,
    )
    print(f"stage=bootstrap done elapsed={time.monotonic() - t0:.1f}s", flush=True)

    reg_stress = run_stress_suite(
        df=df,
        feature_cols=feature_cols,
        block_map=block_map,
        model_factory=lambda: RegistryExpertModel(random_state=17),
        split_artifact=fixed_v2,
        seed=17,
    )
    print(f"stage=registry_stress done elapsed={time.monotonic() - t0:.1f}s", flush=True)

    rob_stress = run_stress_suite(
        df=df,
        feature_cols=feature_cols,
        block_map=block_map,
        model_factory=lambda: RobustExpertModel(random_state=17),
        split_artifact=fixed_v2,
        seed=17,
    )
    print(f"stage=robust_stress done elapsed={time.monotonic() - t0:.1f}s", flush=True)

    extra_seeds = (101, 211, 307)
    extra_splits = create_fixed_splits(
        df=df,
        n_folds=5,
        seeds=extra_seeds,
        max_time_bins=4,
        dataset_hash=dataset_hash,
        split_id="extra_locked_seeds",
    )
    extra_summary, extra_folds, extra_oofs = _evaluate_extra_seeds(df, feature_cols, extra_splits)
    print(f"stage=extra_seeds done elapsed={time.monotonic() - t0:.1f}s", flush=True)

    tracker = ExperimentTracker(PROJECT_ROOT / "experiments")
    code_ver = _git_sha()
    total_elapsed = float(time.monotonic() - t0)

    for key, run_id, desc in (
        ("equal_blend", "V2-H18-nested-equal-blend", "Equal rank blend of gbcox+aft+rsf"),
        ("nested_opt_blend", "V2-H18-nested-opt-blend", "Inner-CV simplex optimized rank blend"),
    ):
        stats = nested_res["summary"][key]
        cfg = {"run_id": run_id, "models": list(outer_factories.keys()), "split": "fixed_v2"}
        tracker.record_run(
            run_record={
                "run_id": run_id,
                "dataset_hash": dataset_hash,
                "split_id": "fixed_v2",
                "config_hash": compute_config_hash(cfg),
                "code_version": code_ver,
                "feature_set": "main,ecog,prior-ae",
                "n_features": len(feature_cols),
                "model": key,
                "metric_id": nested_res["metric_id"],
                "seeds": fixed_v2["seeds"],
                "n_folds": fixed_v2["n_folds"],
                "c_registry": stats["c_registry_mean"],
                "c_registry_std": stats["c_registry_std"],
                "c_trial": None,
                "official_score": None,
                "runtime_sec": total_elapsed,
                "hypothesis": desc,
                "state": "completed",
            },
            fold_records=[],
            oof_by_seed=nested_res["oof_by_seed"][key],
        )

    for run_id, model_name, stress_res, extra_key in (
        ("V2-H15-registry-expert", "registry_expert", reg_stress, "registry_blend"),
        ("V2-H15-robust-expert", "robust_expert", rob_stress, "robust_blend"),
    ):
        cfg = {"run_id": run_id, "split": "fixed_v2", "extra_seeds": list(extra_seeds)}
        tracker.record_run(
            run_record={
                "run_id": run_id,
                "dataset_hash": dataset_hash,
                "split_id": "fixed_v2",
                "config_hash": compute_config_hash(cfg),
                "code_version": code_ver,
                "feature_set": "main,ecog,prior-ae",
                "n_features": len(feature_cols),
                "model": model_name,
                "metric_id": nested_res["metric_id"],
                "seeds": fixed_v2["seeds"],
                "n_folds": fixed_v2["n_folds"],
                "c_registry": stress_res["c_registry_base"],
                "c_registry_std": extra_summary[extra_key]["std"],
                "c_trial": None,
                "official_score": None,
                "stress": {
                    "mean_stress_c": stress_res["mean_stress_c"],
                    "worst_drop": stress_res["worst_drop"],
                },
                "extra_seeds_c_registry": extra_summary[extra_key]["mean"],
                "extra_seeds_std": extra_summary[extra_key]["std"],
                "runtime_sec": total_elapsed,
                "state": "completed",
            },
            fold_records=extra_folds[extra_key],
            oof_by_seed=extra_oofs[extra_key],
        )

    report = {
        "nested_summary": nested_res["summary"],
        "bootstrap_equal_vs_gbcox": boot_eq_vs_gbcox,
        "bootstrap_opt_vs_gbcox": boot_opt_vs_gbcox,
        "registry_expert_stress": {
            "c_registry_base": reg_stress["c_registry_base"],
            "mean_stress_c": reg_stress["mean_stress_c"],
            "worst_drop": reg_stress["worst_drop"],
        },
        "robust_expert_stress": {
            "c_registry_base": rob_stress["c_registry_base"],
            "mean_stress_c": rob_stress["mean_stress_c"],
            "worst_drop": rob_stress["worst_drop"],
        },
        "extra_locked_seeds": {
            "seeds": list(extra_seeds),
            "summary": extra_summary,
        },
        "c_trial": None,
        "official_score": None,
        "elapsed_sec": round(total_elapsed, 2),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
