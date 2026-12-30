from pathlib import Path

import pandas as pd

from kaggle_manager.submission_validator import validate_submission


REAL_SAMPLE = Path("/home/conganh/Documents/novartis-breastcancer/sample_submission.csv")


def _write_sample_copy(path: Path) -> pd.DataFrame:
    df = pd.read_csv(REAL_SAMPLE)
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    df.to_csv(path, index=False)
    return df


def test_valid_submission_against_real_sample(tmp_path):
    sub_path = tmp_path / "valid.csv"
    _write_sample_copy(sub_path)
    result = validate_submission(sub_path, REAL_SAMPLE)
    assert result.is_valid is True
    assert result.errors == []
    assert result.row_count == 6
    assert result.expected_row_count == 6


def test_duplicate_ids_invalid(tmp_path):
    sub_path = tmp_path / "dup.csv"
    df = pd.read_csv(REAL_SAMPLE)
    df.loc[1, "USUBJID"] = df.loc[0, "USUBJID"]
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, REAL_SAMPLE)
    assert result.is_valid is False
    assert any("duplicate" in err.lower() for err in result.errors)
    assert any("missing" in err.lower() for err in result.errors)


def test_missing_ids_invalid(tmp_path):
    sub_path = tmp_path / "missing.csv"
    df = pd.read_csv(REAL_SAMPLE).iloc[:-1].copy()
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5]
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, REAL_SAMPLE)
    assert result.is_valid is False
    assert any("missing" in err.lower() for err in result.errors)
    assert any("row count" in err.lower() for err in result.errors)


def test_extra_ids_invalid(tmp_path):
    sub_path = tmp_path / "extra.csv"
    df = pd.read_csv(REAL_SAMPLE)
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    extra = pd.DataFrame([{"USUBJID": "unexpected_id", "prediction": 0.9}])
    pd.concat([df, extra], ignore_index=True).to_csv(sub_path, index=False)

    result = validate_submission(sub_path, REAL_SAMPLE)
    assert result.is_valid is False
    assert any("unexpected" in err.lower() for err in result.errors)


def test_wrong_columns_invalid(tmp_path):
    sub_path = tmp_path / "bad_cols.csv"
    df = pd.read_csv(REAL_SAMPLE).rename(columns={"prediction": "risk"})
    df["risk"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, REAL_SAMPLE)
    assert result.is_valid is False
    assert any("column mismatch" in err.lower() for err in result.errors)


def test_nan_prediction_invalid(tmp_path):
    sub_path = tmp_path / "nan.csv"
    df = _write_sample_copy(sub_path)
    df.loc[2, "prediction"] = float("nan")
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, REAL_SAMPLE)
    assert result.is_valid is False
    assert any("nan" in err.lower() for err in result.errors)


def test_inf_prediction_invalid(tmp_path):
    sub_path = tmp_path / "inf.csv"
    df = _write_sample_copy(sub_path)
    df.loc[0, "prediction"] = float("inf")
    df.loc[1, "prediction"] = float("-inf")
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, REAL_SAMPLE)
    assert result.is_valid is False
    assert any("infinite" in err.lower() for err in result.errors)


def test_non_numeric_prediction_invalid(tmp_path):
    sub_path = tmp_path / "str.csv"
    df = pd.read_csv(REAL_SAMPLE)
    df["prediction"] = ["0.1", "bad", "0.3", "0.4", "0.5", "0.6"]
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, REAL_SAMPLE)
    assert result.is_valid is False
    assert any("non-numeric" in err.lower() for err in result.errors)


def test_reordered_ids_warning_or_error(tmp_path):
    sub_path = tmp_path / "reordered.csv"
    df = pd.read_csv(REAL_SAMPLE)
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    df.iloc[::-1].to_csv(sub_path, index=False)

    res_warn = validate_submission(sub_path, REAL_SAMPLE, check_order=False)
    assert res_warn.is_valid is True
    assert any("ordering" in w.lower() for w in res_warn.warnings)

    res_err = validate_submission(sub_path, REAL_SAMPLE, check_order=True)
    assert res_err.is_valid is False
    assert any("ordering" in e.lower() for e in res_err.errors)
