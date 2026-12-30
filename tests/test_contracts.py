import pandas as pd
import pytest

from src.data.contracts import (
    validate_aux_directory,
    validate_aux_table,
    validate_feature_columns,
    validate_main_tables,
    validate_merged_table,
)
from src.data.paths import has_competition_data, resolve_data_dir


def _make_main_dfs():
    train = pd.DataFrame(
        {
            "USUBJID": ["A", "B", "C"],
            "STUDYTYPE": [2, 2, 2],
            "STAGEINITDAY": [-500.0, -100.0, -50.0],
            "PROGRESS": [1, 0, 1],
            "PROGRESSDAY": [120.0, 300.0, 200.0],
        }
    )
    test = pd.DataFrame(
        {
            "USUBJID": ["D", "E"],
            "STUDYTYPE": [1, 2],
            "STAGEINITDAY": [-400.0, -20.0],
        }
    )
    return train, test


def test_valid_main_tables_accept_negative_history_days():
    train, test = _make_main_dfs()
    report = validate_main_tables(train, test)
    assert report.is_valid is True
    assert report.errors == []


def test_main_table_violations():
    train, test = _make_main_dfs()
    dup_train = pd.concat([train, train.iloc[[0]]], ignore_index=True)
    assert not validate_main_tables(dup_train, test).is_valid

    overlap_test = test.copy()
    overlap_test.loc[0, "USUBJID"] = "A"
    assert not validate_main_tables(train, overlap_test).is_valid

    leaked_test = test.copy()
    leaked_test["PROGRESS"] = [0, 1]
    assert not validate_main_tables(train, leaked_test).is_valid

    bad_domain = train.copy()
    bad_domain.loc[0, "STUDYTYPE"] = 9
    assert not validate_main_tables(bad_domain, test).is_valid

    bad_day = train.copy()
    bad_day.loc[0, "STAGEINITDAY"] = 100.0
    assert not validate_main_tables(bad_day, test).is_valid

    bad_time = train.copy()
    bad_time.loc[0, "PROGRESSDAY"] = 99.0
    assert not validate_main_tables(bad_time, test).is_valid


def test_aux_table_empty_vs_missing_and_day_cutoff(tmp_path):
    empty_df = pd.DataFrame(columns=["USUBJID", "VSTESTDAY", "HRTRATE"])
    empty_report = validate_aux_table(empty_df, "VS.csv", valid_ids=["A", "B"])
    assert empty_report.is_valid is True
    assert any("empty" in w.lower() for w in empty_report.warnings)

    bad_aux = pd.DataFrame({"USUBJID": ["A"], "VSTESTDAY": [100.0], "HRTRATE": [75.0]})
    assert not validate_aux_table(bad_aux, "VS.csv", valid_ids=["A"]).is_valid

    empty_df.to_csv(tmp_path / "VS.csv", index=False)
    dir_report = validate_aux_directory(tmp_path, expected_tables=("VS.csv", "ECG.csv"))
    assert dir_report.is_valid is False
    assert any("ECG.csv" in e and "missing" in e.lower() for e in dir_report.errors)


def test_merge_and_feature_column_contracts():
    before = pd.DataFrame({"USUBJID": ["A", "B"], "X": [1.0, 2.0]})
    after_ok = pd.DataFrame({"USUBJID": ["A", "B"], "X": [1.0, 2.0], "Y": [3.0, 4.0]})
    after_dup = pd.DataFrame({"USUBJID": ["A", "A", "B"], "X": [1.0, 1.0, 2.0]})

    assert validate_merged_table(before, after_ok).is_valid is True
    assert validate_merged_table(before, after_dup).is_valid is False

    assert validate_feature_columns(["X1", "X2"]).is_valid is True
    assert validate_feature_columns(["X1", "STUDYTYPE"]).is_valid is False
    assert validate_feature_columns(["X1", "USUBJID"]).is_valid is False
    assert validate_feature_columns(["X1", "PROGRESS"]).is_valid is False
    assert validate_feature_columns(["X1", "PROGRESSDAY"]).is_valid is False


def test_real_data_passes_all_contracts():
    data_dir = resolve_data_dir()
    if not has_competition_data(data_dir):
        pytest.skip("competition data not available")
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    main_report = validate_main_tables(train_df, test_df)
    assert main_report.is_valid is True, main_report.errors

    tr_aux = validate_aux_directory(data_dir / "train", valid_ids=train_df["USUBJID"])
    te_aux = validate_aux_directory(data_dir / "test", valid_ids=test_df["USUBJID"])
    assert tr_aux.is_valid is True, tr_aux.errors
    assert te_aux.is_valid is True, te_aux.errors
