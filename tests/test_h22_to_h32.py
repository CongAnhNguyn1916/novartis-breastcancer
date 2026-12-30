import numpy as np
import pandas as pd
import pytest

from src.data.environment import link_environmental_exposure
from src.data.external import (
    audit_external_data_pack,
    load_standardized_external_cohort,
    read_xlsx_sheet_stdlib,
)
from src.data.paths import resolve_external_pack_dir
from src.features.history import verify_rare_mh_preservation
from src.features.interactions import build_clinical_interactions
from src.features.schema import SchemaAwarePreprocessor
from src.models.cox_ridge import CoxRidgeModel
from src.tracking.registry import ExperimentTracker
from src.validation.splits import (
    create_group_holdout_split_60_20_20,
    create_holdout_split_60_20_20,
    evaluate_with_holdout_60_20_20,
    load_holdout_split,
    save_holdout_split,
)


def test_h22_tracker_rejects_mismatched_stats_and_seeds(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments")
    bad_record = {
        "run_id": "BAD-001",
        "model": "cox_l2",
        "backend": "scipy_cox_breslow_l2",
        "seeds": [17, 43],
        "n_folds": 2,
        "c_registry": 0.70,
        "c_registry_std": 0.01,
        "state": "completed",
    }
    folds = [
        {"seed": 17, "fold": 0, "c_registry": 0.60},
        {"seed": 17, "fold": 1, "c_registry": 0.62},
        {"seed": 43, "fold": 0, "c_registry": 0.58},
        {"seed": 43, "fold": 1, "c_registry": 0.64},
    ]
    with pytest.raises(ValueError):
        tracker.record_run(bad_record, folds)

    bad_oof = {
        101: np.zeros(10),
        211: np.zeros(10),
    }
    good_mean_record = dict(bad_record)
    good_mean_record["c_registry"] = 0.61
    good_mean_record["c_registry_std"] = float(np.std([0.60, 0.62, 0.58, 0.64], ddof=0))
    with pytest.raises(ValueError):
        tracker.record_run(good_mean_record, folds, oof_by_seed=bad_oof)


def test_h23_h24_holdout_lock_and_group_split(tmp_path):
    rng = np.random.default_rng(17)
    n = 150
    df = pd.DataFrame(
        {
            "HOSPITAL": rng.choice(["H1", "H2", "H3", "H4", "H5"], size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "PROGRESS": rng.integers(0, 2, size=n),
            "PROGRESSDAY": rng.uniform(110.0, 600.0, size=n),
        }
    )

    grp_split = create_group_holdout_split_60_20_20(df, group_col="HOSPITAL", seed=17)
    tr_h = set(df.iloc[grp_split["train_indices"]]["HOSPITAL"])
    va_h = set(df.iloc[grp_split["val_indices"]]["HOSPITAL"])
    te_h = set(df.iloc[grp_split["test_indices"]]["HOSPITAL"])
    assert not (tr_h & va_h) and not (tr_h & te_h) and not (va_h & te_h)

    holdout = create_holdout_split_60_20_20(df, seed=17, dataset_hash="hash123")
    sp_path = tmp_path / "holdout.json"
    save_holdout_split(holdout, sp_path)
    loaded = load_holdout_split(sp_path, expected_dataset_hash="hash123", expected_n_samples=n)

    locked = evaluate_with_holdout_60_20_20(
        df,
        lambda: CoxRidgeModel(l2=1.0),
        ["x1", "x2"],
        loaded,
        inner_n_folds=3,
        unlock_test=False,
    )
    assert locked["test_locked"] is True
    assert locked["holdout_test_c_registry"] is None
    assert "scipy_cox_breslow_l2" in locked["backends_executed"]

    unlocked = evaluate_with_holdout_60_20_20(
        df,
        lambda: CoxRidgeModel(l2=1.0),
        ["x1", "x2"],
        loaded,
        inner_n_folds=3,
        unlock_test=True,
    )
    assert unlocked["test_locked"] is False
    assert unlocked["holdout_test_c_registry"] is not None


def test_h28_partial_interval_overlap_and_future_block():
    periods = pd.DataFrame(
        {
            "USUBJID": ["P1"],
            "REGION_ID": ["R1"],
            "START_DATE": [10.0],
            "END_DATE": [70.0],
            "LANDMARK_DATE": [99.0],
        }
    )
    exposure = pd.DataFrame(
        {
            "REGION_ID": ["R1", "R1"],
            "MEAS_START_DATE": [0.0, 50.0],
            "MEAS_END_DATE": [50.0, 90.0],
            "PM25": [10.0, 22.0],
        }
    )
    res = link_environmental_exposure(periods, exposure, value_cols=("PM25",))
    assert res["status"] == "ok"
    assert res["df"].loc[0, "ENV_PM25_WEIGHTED_MEAN"] == pytest.approx(14.0)
    assert res["df"].loc[0, "ENV_PM25_COVERAGE"] == pytest.approx(1.0)

    future_exp = exposure.copy()
    future_exp.loc[1, "MEAS_END_DATE"] = 120.0
    blocked = link_environmental_exposure(periods, future_exp, value_cols=("PM25",))
    assert blocked["status"] == "blocked_future_leakage"


def test_h29_h30_rare_binary_preservation_and_interactions():
    df = pd.DataFrame(
        {
            "MHHLG_33": [1.0, 1.0] + [0.0] * 18,
            "MHCOUNT": [2.0] * 20,
            "ECOG_ECOG_delta": [0.0, 1.0] * 10,
            "ECOG_worst": [1.0, 2.0] * 10,
            "PRIORMED_COUNT": [1.0] * 20,
            "ECOG_ECOG_last": [1.0] * 20,
            "PROGRESS": [1, 0] * 10,
            "PROGRESSDAY": np.linspace(120.0, 500.0, 20),
        }
    )
    prep = SchemaAwarePreprocessor(max_missing_rate=0.5, preserve_rare_binary=True)
    prep.fit(df[["MHHLG_33", "MHCOUNT"]])
    assert "MHHLG_33" in prep.kept_num_cols_

    holdout = create_holdout_split_60_20_20(df, seed=17, max_time_bins=2)
    rare_rep = verify_rare_mh_preservation(df, holdout, max_positives=10)
    assert rare_rep["n_rare_mh_columns"] == 1
    assert rare_rep["columns"][0]["column"] == "MHHLG_33"

    inter_df, int_cols = build_clinical_interactions(df)
    assert "INT_MH_X_ECOG_DELTA" in int_cols
    assert "INT_MH_X_ECOG_WORST" in int_cols
    assert "INT_PRIORMED_X_ECOG_LAST" in int_cols
    assert len(inter_df) == len(df)


def test_h26_h27_external_pack_integration():
    ext_dir = resolve_external_pack_dir()
    if not ext_dir.is_dir() or not (ext_dir / "inventory.csv").is_file():
        pytest.skip("external data pack not available")

    audit = audit_external_data_pack(ext_dir)
    assert audit["is_valid"] is True, audit["mismatches"]
    assert audit["breast_cancer_rows"] == 6787
    assert audit["who_rows"] == 55214
    assert audit["total_rows"] == 62001
    assert audit["uci15_duplicates_verified"] is True

    gbsg = load_standardized_external_cohort(ext_dir, "gbsg_rfs")
    assert gbsg["endpoint_type"] == "RFS"
    assert gbsg["novartis_pfs_compatible"] is False
    assert gbsg["allow_naive_merge_with_novartis"] is False
    assert gbsg["n_rows"] == 686

    who_head = read_xlsx_sheet_stdlib(ext_dir / "WHO.xlsx", max_rows=5)
    assert len(who_head) == 5
    assert "city" in who_head.columns and "year" in who_head.columns
