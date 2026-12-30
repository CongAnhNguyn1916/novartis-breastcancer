import numpy as np
import pandas as pd

from src.features.schema import (
    OTHER_TOKEN,
    UNKNOWN_TOKEN,
    SchemaAwarePreprocessor,
    load_feature_schema,
    profile_dataframe,
)


def test_load_feature_schema_contains_expected_keys():
    schema = load_feature_schema()
    assert schema["id_col"] == "USUBJID"
    assert schema["landmark_day"] == 99.0
    assert 97 in schema["categorical_columns"]["ETHNIC"]
    assert 99 in schema["categorical_columns"]["HISTGRAD"]


def test_profile_dataframe_excludes_metadata_and_targets():
    df = pd.DataFrame(
        {
            "USUBJID": ["A", "B"],
            "STUDYTYPE": [2, 2],
            "PROGRESS": [1, 0],
            "PROGRESSDAY": [120.0, 200.0],
            "X": [1.0, np.nan],
        }
    )
    prof = profile_dataframe(df)
    assert len(prof) == 1
    assert prof[0]["name"] == "X"
    assert prof[0]["missing_pct"] == 0.5
    assert prof[0]["min"] == 1.0
    assert prof[0]["max"] == 1.0


def test_schema_preprocessor_unknown_rare_and_unseen_categories():
    train = pd.DataFrame(
        {
            "ETHNIC": [1, 1, 1, 1, 2, 2, 2, 97, 98, 3],
            "NUM": [1.0, 2.0, 3.0, 4.0, np.nan, 6.0, 7.0, 8.0, 9.0, 10.0],
            "HIGH_MISS": [np.nan] * 9 + [1.0],
            "CONST": [5.0] * 10,
        }
    )
    val = pd.DataFrame(
        {
            "ETHNIC": [1, 97, 999, np.nan],
            "NUM": [2.0, np.nan, 1000.0, 5.0],
            "HIGH_MISS": [1.0, 2.0, 3.0, 4.0],
            "CONST": [99.0, 99.0, 99.0, 99.0],
        }
    )

    prep = SchemaAwarePreprocessor(
        categorical_unknown_codes={"ETHNIC": [97, 98]},
        min_category_freq=3,
        max_missing_rate=0.8,
        add_missing_indicators=True,
    )
    X_tr = prep.fit_transform(train)
    X_va = prep.transform(val)

    assert "HIGH_MISS" not in prep.kept_num_cols_
    assert "CONST" not in prep.kept_num_cols_
    assert "NUM" in prep.kept_num_cols_
    assert "NUM__ISNA" in prep.output_feature_names_
    assert f"ETHNIC__{UNKNOWN_TOKEN}" in prep.output_feature_names_
    assert f"ETHNIC__{OTHER_TOKEN}" in prep.output_feature_names_
    assert "ETHNIC__97" not in prep.output_feature_names_
    assert "ETHNIC__98" not in prep.output_feature_names_
    assert "ETHNIC__3" not in prep.output_feature_names_

    assert X_tr.shape[1] == X_va.shape[1]
    assert np.all(np.isfinite(X_tr))
    assert np.all(np.isfinite(X_va))

    unk_idx = prep.output_feature_names_.index(f"ETHNIC__{UNKNOWN_TOKEN}")
    other_idx = prep.output_feature_names_.index(f"ETHNIC__{OTHER_TOKEN}")
    assert X_va[1, unk_idx] == 1.0
    assert X_va[2, other_idx] == 1.0
    assert X_va[3, other_idx] == 1.0
