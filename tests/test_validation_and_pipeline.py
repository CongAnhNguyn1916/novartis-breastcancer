import numpy as np
import pandas as pd
import pytest

from kaggle_manager.submission_validator import validate_submission
from src.data.paths import has_competition_data, resolve_data_dir
from src.ensemble.blender import rank_average
from src.features.pipeline import build_feature_matrix
from src.models.baseline import RidgeSurvivalRiskModel
from src.validation.cv import domain_shift_stress_test, repeated_cv_evaluate
from src.validation.metrics import harrell_c_index


def test_harrell_c_index_known_cases():
    times = np.array([10.0, 20.0, 30.0, 40.0])
    events = np.array([1, 1, 1, 1])

    assert harrell_c_index(times, events, [4.0, 3.0, 2.0, 1.0]) == pytest.approx(1.0)
    assert harrell_c_index(times, events, [1.0, 2.0, 3.0, 4.0]) == pytest.approx(0.0)
    assert harrell_c_index(times, events, [2.0, 2.0, 2.0, 2.0]) == pytest.approx(0.5)

    events_censored = np.array([0, 1, 1, 0])
    assert harrell_c_index(times, events_censored, [0.1, 0.9, 0.5, 0.2]) == pytest.approx(1.0)


def test_rank_average_behavior():
    p1 = np.array([10.0, 20.0, 30.0])
    p2 = np.array([100.0, 200.0, 300.0])
    blended = rank_average([p1, p2], weights=[1.0, 3.0])
    assert blended.shape == (3,)
    assert blended[0] < blended[1] < blended[2]
    assert np.all(np.isfinite(blended))


def test_pipeline_smoke_with_real_data(tmp_path):
    data_dir = resolve_data_dir()
    if not has_competition_data(data_dir):
        pytest.skip("competition data not available")

    train_raw = pd.read_csv(data_dir / "train.csv")
    test_raw = pd.read_csv(data_dir / "test.csv")
    sample_path = data_dir / "sample_submission.csv"

    train_df, train_cols = build_feature_matrix(train_raw, aux_dir=data_dir / "train")
    test_df, test_cols = build_feature_matrix(test_raw, aux_dir=data_dir / "test")
    shared_cols = [c for c in train_cols if c in set(test_cols)]
    assert len(shared_cols) > 50
    assert "STUDYTYPE" not in shared_cols

    cv_res = repeated_cv_evaluate(
        df=train_df,
        model_factory=lambda: RidgeSurvivalRiskModel(alpha=10.0),
        feature_cols=shared_cols,
        n_folds=5,
        seeds=(17, 43, 71),
    )
    assert 0.0 <= cv_res["cv_mean"] <= 1.0
    assert np.isfinite(cv_res["cv_std"])
    assert len(cv_res["fold_scores"]) == 15

    stress = domain_shift_stress_test(
        df=train_df,
        model_factory=lambda: RidgeSurvivalRiskModel(alpha=10.0),
        feature_cols=shared_cols,
        group_col="STUDYTYPE",
    )
    assert stress["mean_c_index"] is None

    m1 = RidgeSurvivalRiskModel(alpha=10.0).fit(
        train_df[shared_cols], train_df["PROGRESSDAY"], train_df["PROGRESS"]
    )
    m2 = RidgeSurvivalRiskModel(alpha=100.0).fit(
        train_df[shared_cols], train_df["PROGRESSDAY"], train_df["PROGRESS"]
    )
    preds = rank_average([m1.predict(test_df[shared_cols]), m2.predict(test_df[shared_cols])])

    sub_df = pd.DataFrame({"USUBJID": test_df["USUBJID"], "prediction": preds})
    sub_path = tmp_path / "smoke_submission.csv"
    sub_df.to_csv(sub_path, index=False)

    validation = validate_submission(sub_path, sample_path)
    assert validation.is_valid is True
    assert validation.errors == []


def test_v2_feature_builder_and_schema_cox_integration():
    from src.features.pipeline import build_v2_feature_matrix
    from src.models.cox_ridge import CoxRidgeModel

    data_dir = resolve_data_dir()
    if not has_competition_data(data_dir):
        pytest.skip("competition data not available")

    train_raw = pd.read_csv(data_dir / "train.csv")
    df, feat_cols, block_map = build_v2_feature_matrix(
        main_df=train_raw,
        aux_dir=data_dir / "train",
        blocks=("main", "vs", "ecog", "ecg", "qs", "prior"),
        include_process=True,
    )
    assert len(df) == len(train_raw)
    assert "STUDYTYPE" not in feat_cols
    assert "USUBJID" not in feat_cols
    assert "vs" in block_map and "vs_process" in block_map
    assert "prior" in block_map

    model = CoxRidgeModel(l2=1.0, use_schema_preprocessor=True)
    split = int(0.8 * len(df))
    model.fit(
        df.iloc[:split][feat_cols],
        df.iloc[:split]["PROGRESSDAY"],
        df.iloc[:split]["PROGRESS"],
    )
    preds = model.predict(df.iloc[split:][feat_cols])
    assert preds.shape == (len(df) - split,)
    assert np.all(np.isfinite(preds))
