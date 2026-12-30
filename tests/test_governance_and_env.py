import csv

import numpy as np
import pandas as pd
import pytest

from scripts.audit_tables import audit_tables
from src.data.clean import clean_auxiliary_table
from src.data.environment import link_environmental_exposure
from src.data.paths import has_competition_data, resolve_config_path, resolve_data_dir
from src.features.history import (
    add_mh_presence_feature,
    audit_rare_binary_fold_coverage,
    select_mh_columns,
)
from src.validation.splits import create_fixed_splits, create_holdout_split_60_20_20


def test_source_manifest_blocks_unverified_external_sources():
    manifest_path = resolve_config_path("source_manifest.csv")
    with manifest_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) >= 2
    for row in rows:
        if row["source_id"] != "novartis_zip":
            assert row["competition_allowed"] == "false"
            assert row["endpoint_compatible"] == "false"
            if row["permission_status"] == "pending_verification":
                assert row["download_allowed"] == "false"


def test_clean_auxiliary_table_preserves_raw_and_flags_inverted_dates():
    raw = pd.DataFrame(
        {
            "USUBJID": ["P2", "P1"],
            "PTMEDSTARTDAY": [-100.5, -500.0],
            "PTMEDENDDAY": [-200.0, -400.5],
        }
    )
    raw_copy = raw.copy()
    cleaned, review_queue, audit_log = clean_auxiliary_table(
        raw, "PriorMED", start_col="PTMEDSTARTDAY", end_col="PTMEDENDDAY"
    )
    pd.testing.assert_frame_equal(raw, raw_copy)
    assert cleaned["USUBJID"].tolist() == ["P1", "P2"]
    assert cleaned.loc[0, "PTMEDSTARTDAY"] == pytest.approx(-500.0)
    assert cleaned.loc[0, "PTMEDENDDAY"] == pytest.approx(-400.5)
    assert cleaned.loc[1, "PTMEDSTARTDAY"] == pytest.approx(-100.5)
    assert np.isnan(cleaned.loc[1, "PTMEDENDDAY"])
    assert len(review_queue) == 1
    assert len(audit_log) == 1

    bad = pd.DataFrame({"USUBJID": ["P1"], "PTMEDSTARTDAY": [-10.0], "PTMEDENDDAY": [100.0]})
    with pytest.raises(ValueError):
        clean_auxiliary_table(bad, "PriorMED", start_col="PTMEDSTARTDAY", end_col="PTMEDENDDAY")


def test_history_helpers_and_rare_fold_coverage():
    cols = ["MHCOUNT", "MHSOC_1", "MHHLG_1", "MHHLG_2", "OTHER"]
    assert select_mh_columns(cols, mode="detailed") == ["MHCOUNT", "MHHLG_1", "MHHLG_2"]
    assert select_mh_columns(cols, mode="parent") == ["MHCOUNT", "MHSOC_1"]
    assert select_mh_columns(cols, mode="both") == ["MHCOUNT", "MHSOC_1", "MHHLG_1", "MHHLG_2"]

    df = pd.DataFrame(
        {
            "MHCOUNT": [1] * 20,
            "MHSOC_1": [1.0, np.nan] + [0.0] * 18,
            "MHHLG_1": [1.0] * 2 + [0.0] * 18,
            "PROGRESS": [1, 0] * 10,
            "PROGRESSDAY": np.linspace(120.0, 500.0, 20),
        }
    )
    out = add_mh_presence_feature(df)
    assert "MH_HAS_RECORD" in out.columns
    assert "MHHLG_1" in out.columns

    splits = create_fixed_splits(df, n_folds=5, seeds=(17,), max_time_bins=2)
    cov = audit_rare_binary_fold_coverage(df, splits, ["MHHLG_1"], min_positive=10)
    assert len(cov) == 1
    assert cov[0]["total_positive"] == 2
    assert len(cov[0]["train_fold_positives"]) == 5


def test_environment_linkage_weighted_average_and_leakage_block():
    periods = pd.DataFrame(
        {
            "USUBJID": ["P1", "P1"],
            "REGION_ID": ["R1", "R2"],
            "START_DATE": [0, 60],
            "END_DATE": [60, 90],
            "LANDMARK_DATE": [99, 99],
        }
    )
    exposure = pd.DataFrame(
        {
            "REGION_ID": ["R1", "R2"],
            "START_DATE": [0, 60],
            "END_DATE": [60, 90],
            "PM25": [10.0, 16.0],
        }
    )
    res = link_environmental_exposure(periods, exposure, value_cols=("PM25",))
    assert res["status"] == "ok"
    assert res["df"].loc[0, "ENV_PM25_WEIGHTED_MEAN"] == pytest.approx(12.0)
    assert res["df"].loc[0, "ENV_PM25_COVERAGE"] == pytest.approx(1.0)

    future_periods = periods.copy()
    future_periods.loc[1, "LANDMARK_DATE"] = 80
    res_future = link_environmental_exposure(future_periods, exposure, value_cols=("PM25",))
    assert res_future["status"] == "blocked_future_leakage"
    assert res_future["df"] is None

    res_missing = link_environmental_exposure(pd.DataFrame({"USUBJID": ["P1"]}), exposure)
    assert res_missing["status"] == "unavailable"


def test_holdout_split_60_20_20():
    rng = np.random.default_rng(17)
    df = pd.DataFrame(
        {
            "PROGRESS": rng.integers(0, 2, size=200),
            "PROGRESSDAY": rng.uniform(100.0, 1000.0, size=200),
        }
    )
    split = create_holdout_split_60_20_20(df, seed=17)
    assert split["is_internal_holdout"] is True
    assert split["counts"] == {"train": 120, "val": 40, "test": 40}


def test_audit_tables_real_data():
    data_dir = resolve_data_dir()
    if not has_competition_data(data_dir):
        pytest.skip("competition data not available")
    result = audit_tables(data_dir)
    assert result["n_tables"] == 9
    assert result["n_inventory_rows"] == 338
    assert result["n_mh_columns"] == 97
    assert result["total_day_gt_99_violations"] == 0
    assert result["total_exact_duplicate_rows"] == 0


def test_external_cohort_eligibility_and_mapping():
    from src.data.external import (
        check_external_cohort_eligibility,
        validate_external_schema_mapping,
    )

    assert check_external_cohort_eligibility("novartis_zip")["eligible"] is True
    for ext_id in ("who_air_quality", "nci_seer_census", "msk_chord", "genie_bpc_brca", "esme_mbc"):
        res = check_external_cohort_eligibility(ext_id)
        assert res["status"] == "blocked_external"
        assert res["eligible"] is False

    mapping_res = validate_external_schema_mapping(
        [
            {
                "source": "ext",
                "table": "t",
                "source_field": "age",
                "canonical_field": "AGEGROUP",
                "unit_in": "years",
                "unit_out": "bin",
                "status": "verified",
            },
            {
                "source": "ext",
                "table": "t",
                "source_field": "os",
                "canonical_field": "PROGRESSDAY",
                "unit_in": "days",
                "unit_out": "days",
                "status": "incompatible",
            },
        ]
    )
    assert mapping_res["is_valid"] is True
    assert len(mapping_res["verified_mappings"]) == 1
    assert len(mapping_res["rejected_mappings"]) == 1
