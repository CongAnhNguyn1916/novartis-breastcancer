from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "2"

import numpy as np
import pandas as pd

from src.data.environment import link_environmental_exposure, load_who_air_quality_windows
from src.data.external import audit_external_data_pack, load_standardized_external_cohort
from src.data.paths import compute_dataset_hash, resolve_data_dir, resolve_external_pack_dir
from src.features.history import verify_rare_mh_preservation
from src.features.pipeline import build_v2_feature_matrix
from src.models.cox_ridge import CoxRidgeModel
from src.models.xgb_cox import XGBCoxModel
from src.validation.splits import (
    create_holdout_split_60_20_20,
    evaluate_with_holdout_60_20_20,
    load_holdout_split,
    save_holdout_split,
)


def _run_e0_e3_fixture(who_path: Path) -> dict:
    who_windows = load_who_air_quality_windows(who_path, max_rows=500)
    valid_pm25 = who_windows.dropna(subset=["PM25"])
    sample_regions = valid_pm25["REGION_ID"].unique().tolist()[:6]
    env_sub = valid_pm25[valid_pm25["REGION_ID"].isin(sample_regions)].copy()
    if env_sub.empty:
        return {"status": "skipped_no_pm25_rows"}

    region_pm25 = env_sub.groupby("REGION_ID")["PM25"].mean().to_dict()
    rng = np.random.default_rng(17)
    n = 180
    regions = rng.choice(list(region_pm25.keys()), size=n)
    age = rng.normal(size=n)
    pm25_true = np.array([region_pm25[r] for r in regions], dtype=np.float64)
    pm25_z = (pm25_true - pm25_true.mean()) / max(pm25_true.std(), 1e-6)
    lin = 0.6 * age + 0.7 * pm25_z + 0.4 * (age * pm25_z)
    u = np.clip(rng.uniform(size=n), 1e-6, 1.0 - 1e-6)
    ev_t = -np.log(u) / np.exp(lin) * 200.0 + 100.0
    cens_t = rng.uniform(160.0, 500.0, size=n)
    times = np.minimum(ev_t, cens_t)
    events = (ev_t <= cens_t).astype(int)

    periods = pd.DataFrame(
        {
            "USUBJID": [f"ENV_{i:04d}" for i in range(n)],
            "REGION_ID": regions,
            "START_DATE": 2018.0,
            "END_DATE": 2020.0,
            "LANDMARK_DATE": 2021.0,
        }
    )
    linked = link_environmental_exposure(periods, env_sub, value_cols=("PM25",))
    if linked["status"] != "ok":
        return {"status": linked["status"], "errors": linked["errors"]}

    base_df = pd.DataFrame(
        {
            "USUBJID": periods["USUBJID"],
            "age": age,
            "PROGRESS": events,
            "PROGRESSDAY": times,
        }
    ).merge(linked["df"], on="USUBJID", how="left")
    base_df["ENV_PM25_HAS_DATA"] = base_df["ENV_PM25_WEIGHTED_MEAN"].notna().astype(float)
    base_df["INT_AGE_X_PM25"] = base_df["age"] * base_df["ENV_PM25_WEIGHTED_MEAN"]

    split = create_holdout_split_60_20_20(base_df, seed=17, max_time_bins=2)
    configs = {
        "E0_base": ["age"],
        "E1_presence_flag": ["age", "ENV_PM25_HAS_DATA"],
        "E2_pm25": ["age", "ENV_PM25_WEIGHTED_MEAN"],
        "E3_interaction": ["age", "ENV_PM25_WEIGHTED_MEAN", "INT_AGE_X_PM25"],
    }
    scores = {}
    for name, cols in configs.items():
        res = evaluate_with_holdout_60_20_20(
            base_df,
            lambda: CoxRidgeModel(l2=0.5),
            cols,
            split,
            inner_n_folds=3,
            unlock_test=False,
        )
        scores[name] = {
            "train_cv_mean": round(res["train_cv_mean"], 6),
            "val_c": round(res["val_c_registry"], 6),
        }
    return {
        "status": "synthetic_who_linkage_verified",
        "novartis_env_status": "blocked_missing_geo_time_keys",
        "n_regions_used": len(region_pm25),
        "scores": scores,
        "delta_E2_minus_E0_val": round(
            scores["E2_pm25"]["val_c"] - scores["E0_base"]["val_c"], 6
        ),
    }


def main() -> int:
    t0 = time.monotonic()
    data_dir = resolve_data_dir()
    ext_dir = resolve_external_pack_dir()
    train_raw = pd.read_csv(data_dir / "train.csv")
    dataset_hash = compute_dataset_hash(data_dir)

    holdout_path = PROJECT_ROOT / "experiments" / "private" / "splits" / "holdout_60_20_20.json"
    if holdout_path.is_file():
        holdout = load_holdout_split(
            holdout_path,
            expected_dataset_hash=dataset_hash,
            expected_n_samples=len(train_raw),
        )
    else:
        holdout = create_holdout_split_60_20_20(
            train_raw,
            seed=17,
            max_time_bins=4,
            dataset_hash=dataset_hash,
        )
        save_holdout_split(holdout, holdout_path)

    rare_mh = verify_rare_mh_preservation(train_raw, holdout, max_positives=10)

    experiments = [
        ("A0_core", ("main",), "core_only", False, False, False),
        ("A1_core_mh", ("main",), "core_plus_mh", False, False, False),
        ("A2_core_long", ("main", "vs", "ecog", "ecg", "qs"), "core_only", False, False, False),
        ("A3_selected", ("main", "ecog", "prior"), "core_plus_mh_cm", False, False, False),
        ("A3_interact", ("main", "ecog", "prior"), "core_plus_mh_cm", False, True, False),
        ("A4_proc_miss", ("main", "ecog", "prior"), "core_plus_mh_cm", True, False, True),
    ]

    a_results = []
    best_entry = None
    best_cfg = None
    for exp_id, blocks, subset, inc_proc, inc_int, add_miss in experiments:
        df, cols, _ = build_v2_feature_matrix(
            main_df=train_raw,
            aux_dir=data_dir / "train" if len(blocks) > 1 else None,
            blocks=blocks,
            main_subset=subset,
            include_process=inc_proc,
            include_interactions=inc_int,
            drop_ae_block=True,
        )
        cox_res = evaluate_with_holdout_60_20_20(
            df,
            lambda am=add_miss: CoxRidgeModel(
                l2=0.5, use_schema_preprocessor=True, add_missing_indicators=am
            ),
            cols,
            holdout,
            inner_n_folds=5,
            seed=17,
            unlock_test=False,
        )
        gb_res = evaluate_with_holdout_60_20_20(
            df,
            lambda: XGBCoxModel(
                n_estimators=80, learning_rate=0.05, max_depth=2, l2_leaf=2.0, random_state=17
            ),
            cols,
            holdout,
            inner_n_folds=5,
            seed=17,
            unlock_test=False,
        )
        row = {
            "experiment": exp_id,
            "n_features": len(cols),
            "cox_train_cv": round(cox_res["train_cv_mean"], 6),
            "cox_val_c": round(cox_res["val_c_registry"], 6),
            "cox_backend": ",".join(cox_res["backends_executed"]),
            "gbcox_train_cv": round(gb_res["train_cv_mean"], 6),
            "gbcox_val_c": round(gb_res["val_c_registry"], 6),
            "gbcox_backend": ",".join(gb_res["backends_executed"]),
            "test_locked": True,
        }
        a_results.append(row)
        score_key = 0.5 * (gb_res["train_cv_mean"] + gb_res["val_c_registry"])
        if best_entry is None or score_key > best_entry[0]:
            best_entry = (score_key, exp_id, "gbcox")
            best_cfg = (blocks, subset, inc_proc, inc_int, add_miss)

    b_blocks, b_subset, b_proc, b_int, _ = best_cfg
    df_best, cols_best, _ = build_v2_feature_matrix(
        main_df=train_raw,
        aux_dir=data_dir / "train" if len(b_blocks) > 1 else None,
        blocks=b_blocks,
        main_subset=b_subset,
        include_process=b_proc,
        include_interactions=b_int,
        drop_ae_block=True,
    )
    unlocked = evaluate_with_holdout_60_20_20(
        df_best,
        lambda: XGBCoxModel(
            n_estimators=80, learning_rate=0.05, max_depth=2, l2_leaf=2.0, random_state=17
        ),
        cols_best,
        holdout,
        inner_n_folds=5,
        seed=17,
        unlock_test=True,
        refit_train_plus_val=True,
    )

    unlock_audit_path = PROJECT_ROOT / "experiments" / "private" / "holdout_unlock_audit.json"
    unlock_audit_path.parent.mkdir(parents=True, exist_ok=True)
    unlock_audit_path.write_text(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "selected_experiment": best_entry[1],
                "model": best_entry[2],
                "backend": unlocked["backends_executed"],
                "split_id": unlocked["split_id"],
                "is_internal_holdout": True,
                "holdout_test_c_registry": unlocked["holdout_test_c_registry"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    ext_audit = None
    ext_benchmarks = {}
    env_fixture = None
    if ext_dir.is_dir():
        ext_audit = audit_external_data_pack(ext_dir)
        for cohort in ("gbsg_rfs", "rotterdam_rfs"):
            c_data = load_standardized_external_cohort(ext_dir, cohort)
            c_df = c_data["df"].rename(columns={"TIME_DAYS": "PROGRESSDAY", "EVENT": "PROGRESS"})
            c_split = create_holdout_split_60_20_20(c_df, seed=17, max_time_bins=4)
            c_cox = evaluate_with_holdout_60_20_20(
                c_df,
                lambda: CoxRidgeModel(l2=0.5),
                c_data["feature_cols"],
                c_split,
                inner_n_folds=5,
                seed=17,
                unlock_test=True,
            )
            c_gb = evaluate_with_holdout_60_20_20(
                c_df,
                lambda: XGBCoxModel(
                    n_estimators=80, learning_rate=0.05, max_depth=2, l2_leaf=2.0, random_state=17
                ),
                c_data["feature_cols"],
                c_split,
                inner_n_folds=5,
                seed=17,
                unlock_test=True,
            )
            ext_benchmarks[cohort] = {
                "endpoint_type": c_data["endpoint_type"],
                "allow_naive_merge_with_novartis": c_data["allow_naive_merge_with_novartis"],
                "counts": c_split["counts"],
                "cox_val_c": round(c_cox["val_c_registry"], 6),
                "cox_test_c": round(c_cox["holdout_test_c_registry"], 6),
                "gbcox_val_c": round(c_gb["val_c_registry"], 6),
                "gbcox_test_c": round(c_gb["holdout_test_c_registry"], 6),
                "gbcox_backend": ",".join(c_gb["backends_executed"]),
            }
        who_path = ext_dir / "WHO.xlsx"
        if who_path.is_file():
            env_fixture = _run_e0_e3_fixture(who_path)

    report = {
        "holdout_split_id": holdout["split_id"],
        "holdout_counts": holdout["counts"],
        "holdout_events": holdout["events"],
        "rare_mh_count": rare_mh["n_rare_mh_columns"],
        "a0_a4_results": a_results,
        "frozen_winner": {
            "experiment": best_entry[1],
            "model": best_entry[2],
            "backend": unlocked["backends_executed"],
            "train_cv_mean": round(unlocked["train_cv_mean"], 6),
            "val_c_registry": round(unlocked["val_c_registry"], 6),
            "holdout_test_c_registry": round(unlocked["holdout_test_c_registry"], 6),
            "is_internal_holdout": True,
            "c_trial": None,
            "official_score": None,
        },
        "external_pack_audit": (
            {
                "is_valid": ext_audit["is_valid"],
                "n_files": ext_audit["n_files"],
                "breast_cancer_rows": ext_audit["breast_cancer_rows"],
                "who_rows": ext_audit["who_rows"],
                "total_rows": ext_audit["total_rows"],
                "uci15_duplicates_verified": ext_audit["uci15_duplicates_verified"],
                "mismatches": ext_audit["mismatches"],
            }
            if ext_audit
            else None
        ),
        "external_standalone_benchmarks": ext_benchmarks,
        "env_e0_e3_fixture": env_fixture,
        "elapsed_sec": round(float(time.monotonic() - t0), 2),
    }

    report_path = PROJECT_ROOT / "experiments" / "private" / "a0_a4_and_external_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
