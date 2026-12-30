from pathlib import Path

import pandas as pd
import pytest

from kaggle_manager.submission_validator import validate_submission
from src.data.paths import has_competition_data, resolve_data_dir


SYNTHETIC_IDS = [f"SUBJ_{i:03d}" for i in range(1, 7)]


def _make_sample(tmp_path: Path) -> Path:
    sample_path = tmp_path / "sample_submission.csv"
    pd.DataFrame({"USUBJID": SYNTHETIC_IDS, "prediction": [0.0] * 6}).to_csv(
        sample_path, index=False
    )
    return sample_path


def _write_sample_copy(sample_path: Path, path: Path) -> pd.DataFrame:
    df = pd.read_csv(sample_path)
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    df.to_csv(path, index=False)
    return df


def test_valid_submission_against_synthetic_sample(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = tmp_path / "valid.csv"
    _write_sample_copy(sample_path, sub_path)
    result = validate_submission(sub_path, sample_path)
    assert result.is_valid is True
    assert result.errors == []
    assert result.row_count == 6
    assert result.expected_row_count == 6


def test_duplicate_ids_invalid(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = tmp_path / "dup.csv"
    df = pd.read_csv(sample_path)
    df.loc[1, "USUBJID"] = df.loc[0, "USUBJID"]
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, sample_path)
    assert result.is_valid is False
    assert any("duplicate" in err.lower() for err in result.errors)
    assert any("missing" in err.lower() for err in result.errors)


def test_missing_ids_invalid(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = tmp_path / "missing.csv"
    df = pd.read_csv(sample_path).iloc[:-1].copy()
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5]
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, sample_path)
    assert result.is_valid is False
    assert any("missing" in err.lower() for err in result.errors)
    assert any("row count" in err.lower() for err in result.errors)


def test_extra_ids_invalid(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = tmp_path / "extra.csv"
    df = pd.read_csv(sample_path)
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    extra = pd.DataFrame([{"USUBJID": "unexpected_id", "prediction": 0.9}])
    pd.concat([df, extra], ignore_index=True).to_csv(sub_path, index=False)

    result = validate_submission(sub_path, sample_path)
    assert result.is_valid is False
    assert any("unexpected" in err.lower() for err in result.errors)


def test_wrong_columns_invalid(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = tmp_path / "bad_cols.csv"
    df = pd.read_csv(sample_path).rename(columns={"prediction": "risk"})
    df["risk"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, sample_path)
    assert result.is_valid is False
    assert any("column mismatch" in err.lower() for err in result.errors)


def test_nan_prediction_invalid(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = tmp_path / "nan.csv"
    df = _write_sample_copy(sample_path, sub_path)
    df.loc[2, "prediction"] = float("nan")
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, sample_path)
    assert result.is_valid is False
    assert any("nan" in err.lower() for err in result.errors)


def test_inf_prediction_invalid(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = tmp_path / "inf.csv"
    df = _write_sample_copy(sample_path, sub_path)
    df.loc[0, "prediction"] = float("inf")
    df.loc[1, "prediction"] = float("-inf")
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, sample_path)
    assert result.is_valid is False
    assert any("infinite" in err.lower() for err in result.errors)


def test_non_numeric_prediction_invalid(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = tmp_path / "str.csv"
    df = pd.read_csv(sample_path)
    df["prediction"] = ["0.1", "bad", "0.3", "0.4", "0.5", "0.6"]
    df.to_csv(sub_path, index=False)

    result = validate_submission(sub_path, sample_path)
    assert result.is_valid is False
    assert any("non-numeric" in err.lower() for err in result.errors)


def test_reordered_ids_warning_or_error(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = tmp_path / "reordered.csv"
    df = pd.read_csv(sample_path)
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    df.iloc[::-1].to_csv(sub_path, index=False)

    res_warn = validate_submission(sub_path, sample_path, check_order=False)
    assert res_warn.is_valid is True
    assert any("ordering" in w.lower() for w in res_warn.warnings)

    res_err = validate_submission(sub_path, sample_path, check_order=True)
    assert res_err.is_valid is False
    assert any("ordering" in e.lower() for e in res_err.errors)


def test_valid_submission_against_real_sample_integration(tmp_path):
    data_dir = resolve_data_dir()
    if not has_competition_data(data_dir):
        pytest.skip("competition data not available")
    sample_path = data_dir / "sample_submission.csv"
    sub_path = tmp_path / "real_valid.csv"
    df = pd.read_csv(sample_path)
    df["prediction"] = [float(i + 1) / 10.0 for i in range(len(df))]
    df.to_csv(sub_path, index=False)
    result = validate_submission(sub_path, sample_path)
    assert result.is_valid is True
    assert result.errors == []
