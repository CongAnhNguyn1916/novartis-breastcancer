import numpy as np
import pandas as pd
import pytest

from src.features.prior_therapy import (
    extract_prior_med_features,
    extract_prior_rad_features,
    extract_prior_sur_features,
    extract_prior_therapy_features,
)


def test_prior_therapy_shuffle_negative_days_and_invalid_duration():
    med = pd.DataFrame(
        {
            "USUBJID": ["P1", "P1", "UNKNOWN"],
            "PTMEDNAM": [1, 3, 2],
            "PTMEDSTARTDAY": [-5000.0, -100.0, -50.0],
            "PTMEDENDDAY": [-4900.0, -200.0, -10.0],
            "PTMEDSET": [1.0, 2.0, 1.0],
            "PTMEDBRESP": [2.0, np.nan, 1.0],
            "PTMEDREAS": [1.0, 2.0, 1.0],
        }
    )
    rad = pd.DataFrame(
        {
            "USUBJID": ["P1"],
            "RADIOSTARTDAY": [-300.0],
            "RADIOENDDAY": [-250.0],
            "RADIOSET": [2.0],
            "RADIOLOC": [99],
        }
    )
    sur = pd.DataFrame(
        {
            "USUBJID": ["P1"],
            "SURGERYDAY": [-6000.0],
            "SURGERYRESIDIS": [98.0],
        }
    )

    df1, clin1, proc1 = extract_prior_therapy_features(med, rad, sur, ["P1", "P2"])
    df2, clin2, proc2 = extract_prior_therapy_features(
        med.iloc[::-1].reset_index(drop=True), rad, sur, ["P1", "P2"]
    )
    pd.testing.assert_frame_equal(df1, df2)
    assert clin1 == clin2
    assert proc1 == proc2

    assert df1.loc[0, "PRIORMED_COUNT"] == 2.0
    assert df1.loc[0, "PRIORMED_DUR_MEAN"] == pytest.approx(100.0)
    assert df1.loc[0, "PRIORMED_INVALID_DUR_COUNT"] == 1.0
    assert df1.loc[0, "PRIORMED_PTMEDNAM_CNT_1"] == 1.0
    assert df1.loc[0, "PRIORMED_PTMEDNAM_CNT_3"] == 1.0

    assert df1.loc[0, "PRIORRAD_DUR_MEAN"] == pytest.approx(50.0)
    assert df1.loc[0, "PRIORRAD_RADIOLOC_CNT_OTHER"] == 1.0
    assert df1.loc[0, "PRIORSUR_SURGERYRESIDIS_CNT_98"] == 1.0
    assert not any("SURGERYRESIDIS_mean" in c for c in clin1)

    assert df1.loc[1, "PRIORMED_COUNT"] == 0.0
    assert np.isnan(df1.loc[1, "PRIORMED_DUR_MEAN"])


def test_prior_therapy_day_cutoff_and_empty_tables():
    bad_med = pd.DataFrame(
        {
            "USUBJID": ["P1"],
            "PTMEDNAM": [1],
            "PTMEDSTARTDAY": [-10.0],
            "PTMEDENDDAY": [100.0],
            "PTMEDSET": [1.0],
            "PTMEDBRESP": [1.0],
            "PTMEDREAS": [1.0],
        }
    )
    with pytest.raises(ValueError):
        extract_prior_med_features(bad_med, ["P1"])

    bad_rad = pd.DataFrame(
        {
            "USUBJID": ["P1"],
            "RADIOSTARTDAY": [101.0],
            "RADIOENDDAY": [102.0],
            "RADIOSET": [1.0],
            "RADIOLOC": [1],
        }
    )
    with pytest.raises(ValueError):
        extract_prior_rad_features(bad_rad, ["P1"])

    bad_sur = pd.DataFrame({"USUBJID": ["P1"], "SURGERYDAY": [100.0], "SURGERYRESIDIS": [0.0]})
    with pytest.raises(ValueError):
        extract_prior_sur_features(bad_sur, ["P1"])

    empty_df, clin, _ = extract_prior_therapy_features(None, None, None, ["P1", "P2"])
    assert len(empty_df) == 2
    assert len(clin) > 0
