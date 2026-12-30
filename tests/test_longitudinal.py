import numpy as np
import pandas as pd
import pytest

from src.features.longitudinal import (
    extract_ecg_features,
    extract_ecog_features,
    extract_qs_features,
    extract_vs_features,
)


def _sample_vs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "USUBJID": ["P1", "P1", "P1", "P2", "UNKNOWN"],
            "VSTESTDAY": [0, 0, 20, 10, 5],
            "HRTRATE": [70.0, 80.0, 90.0, 65.0, 100.0],
            "DIABP": [80.0, 80.0, 70.0, 75.0, 90.0],
            "SYSBP": [120.0, 120.0, 130.0, 115.0, 140.0],
            "WEIGHT": [60.0, 60.0, 66.0, 70.0, 80.0],
            "HEIGHT": [160.0, 160.0, 160.0, 170.0, 180.0],
        }
    )


def test_vs_features_shuffle_invariance_and_exact_math():
    vs = _sample_vs()
    shuffled = vs.sample(frac=1.0, random_state=42).reset_index(drop=True)
    pids = ["P1", "P2", "P3"]

    df1, clin1, proc1 = extract_vs_features(vs, pids)
    df2, clin2, proc2 = extract_vs_features(shuffled, pids)
    pd.testing.assert_frame_equal(df1, df2)
    assert clin1 == clin2
    assert proc1 == proc2
    assert df1["USUBJID"].tolist() == pids

    assert df1.loc[0, "VS_HRTRATE_first"] == pytest.approx(75.0)
    assert df1.loc[0, "VS_HRTRATE_last"] == pytest.approx(90.0)
    assert df1.loc[0, "VS_HRTRATE_delta"] == pytest.approx(15.0)
    assert df1.loc[0, "VS_HRTRATE_slope"] == pytest.approx(15.0 / 20.0)
    assert df1.loc[0, "VS_PULSE_PRESSURE_first"] == pytest.approx(40.0)
    assert df1.loc[0, "VS_PULSE_PRESSURE_last"] == pytest.approx(60.0)
    assert df1.loc[0, "VS_WEIGHT_REL_CHANGE"] == pytest.approx(0.1)
    assert df1.loc[0, "VS_VISIT_COUNT"] == pytest.approx(3.0)
    assert df1.loc[0, "VS_UNIQUE_DAYS"] == pytest.approx(2.0)

    assert np.isnan(df1.loc[1, "VS_HRTRATE_delta"])
    assert np.isnan(df1.loc[1, "VS_HRTRATE_slope"])
    assert df1.loc[2, "VS_HAS_DATA"] == 0.0
    assert np.isnan(df1.loc[2, "VS_HRTRATE_mean"])


def test_ecog_features_same_day_worst_and_shuffle():
    ecog = pd.DataFrame(
        {
            "USUBJID": ["P1", "P1", "P1", "P2"],
            "ECOGDAY": [0, 0, 10, 5],
            "ECOG": [1, 2, 0, 1],
        }
    )
    shuffled = ecog.iloc[::-1].reset_index(drop=True)
    df1, clin, _ = extract_ecog_features(ecog, ["P1", "P2", "P3"])
    df2, _, _ = extract_ecog_features(shuffled, ["P1", "P2", "P3"])
    pd.testing.assert_frame_equal(df1, df2)
    assert df1.loc[0, "ECOG_ECOG_first"] == pytest.approx(2.0)
    assert df1.loc[0, "ECOG_ECOG_last"] == pytest.approx(0.0)
    assert df1.loc[0, "ECOG_worst"] == pytest.approx(2.0)
    assert df1.loc[0, "ECOG_PROP_GE2"] == pytest.approx(0.5)
    assert df1.loc[0, "ECOG_ANY_GE2"] == pytest.approx(1.0)
    assert df1.loc[1, "ECOG_PROP_GE2"] == pytest.approx(0.0)
    assert np.isnan(df1.loc[2, "ECOG_PROP_GE2"])


def test_ecg_categorical_not_averaged_and_qs_shuffle():
    ecg = pd.DataFrame(
        {
            "USUBJID": ["P1", "P1"],
            "ECGDAY": [0, 30],
            "QTCFTIME": [400.0, 430.0],
            "QTINTERV": [380.0, 390.0],
            "QTINTERCAT": [1.0, 3.0],
            "QRSINTERV": [90.0, 90.0],
            "PRINTERV": [150.0, 160.0],
            "RRINTERV": [800.0, 810.0],
            "EGHEARTRAT": [70.0, 72.0],
        }
    )
    df1, clin, _ = extract_ecg_features(ecg, ["P1", "P2"])
    df2, _, _ = extract_ecg_features(ecg.iloc[::-1].reset_index(drop=True), ["P1", "P2"])
    pd.testing.assert_frame_equal(df1, df2)
    assert not any("QTINTERCAT_mean" in c for c in clin)
    assert df1.loc[0, "ECG_QTINTERCAT_ANY_1"] == 1.0
    assert df1.loc[0, "ECG_QTINTERCAT_ANY_3"] == 1.0
    assert df1.loc[0, "ECG_QTINTERCAT_LAST_3"] == 1.0
    assert df1.loc[0, "ECG_QTINTERCAT_LAST_1"] == 0.0
    assert df1.loc[0, "ECG_QTCFTIME_delta"] == pytest.approx(30.0)

    qs1 = pd.DataFrame({"USUBJID": ["P1", "P1"], "QSDAY": [0, 10], "SCORE1": [10.0, 20.0], "SCORE2": [50, 60], "SCORE3": [5.0, 5.0]})
    qs2 = pd.DataFrame({"USUBJID": ["P1"], "QSDAY": [5], "SCORE4": [15.0], "SCORE5": [70.0]})
    q_df1, _, _ = extract_qs_features(qs1, qs2, ["P1", "P2"])
    q_df2, _, _ = extract_qs_features(qs1.iloc[::-1].reset_index(drop=True), None, ["P1", "P2"])
    assert q_df1.loc[0, "QS1_SCORE1_slope"] == pytest.approx(1.0)
    assert q_df1.loc[0, "QS2_SCORE4_last"] == pytest.approx(15.0)
    assert np.isnan(q_df2.loc[0, "QS2_SCORE4_last"])


def test_longitudinal_day_cutoff_and_empty_tables():
    bad_vs = _sample_vs().copy()
    bad_vs.loc[0, "VSTESTDAY"] = 100
    with pytest.raises(ValueError):
        extract_vs_features(bad_vs, ["P1", "P2"])

    bad_ecog = pd.DataFrame({"USUBJID": ["P1"], "ECOGDAY": [105], "ECOG": [1]})
    with pytest.raises(ValueError):
        extract_ecog_features(bad_ecog, ["P1"])

    empty_df, clin, proc = extract_vs_features(None, ["P1", "P2"])
    assert len(empty_df) == 2
    assert len(clin) > 0
    assert len(proc) > 0
