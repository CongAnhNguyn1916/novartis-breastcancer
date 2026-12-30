import numpy as np
import pandas as pd

from src.models.cox_ridge import CoxRidgeModel
from src.validation.splits import create_fixed_splits
from src.validation.stress import run_stress_suite


def test_run_stress_suite_synthetic():
    rng = np.random.default_rng(7)
    n = 160
    f1 = rng.normal(size=n)
    f2 = rng.normal(size=n)
    f3 = rng.normal(size=n)
    age = rng.integers(1, 4, size=n)
    lin = 1.2 * f1 + 0.8 * f2
    u = np.clip(rng.uniform(size=n), 1e-6, 1.0 - 1e-6)
    event_t = -np.log(u) / np.exp(lin) * 150.0 + 100.0
    censor_t = rng.uniform(150.0, 500.0, size=n)
    times = np.minimum(event_t, censor_t)
    events = (event_t <= censor_t).astype(int)

    df = pd.DataFrame(
        {
            "USUBJID": [f"P_{i:04d}" for i in range(n)],
            "STUDYTYPE": 2,
            "AGEGROUP": age,
            "f1": f1,
            "f2": f2,
            "f3": f3,
            "PROGRESS": events,
            "PROGRESSDAY": times,
        }
    )
    df.loc[:10, "f3"] = np.nan

    splits = create_fixed_splits(df, n_folds=4, seeds=(17,), max_time_bins=2)
    block_map = {"main": ["AGEGROUP", "f1"], "extra_sig": ["f2"], "noise_blk": ["f3"]}
    feat_cols = ["AGEGROUP", "f1", "f2", "f3"]

    res = run_stress_suite(
        df=df,
        feature_cols=feat_cols,
        block_map=block_map,
        model_factory=lambda: CoxRidgeModel(l2=0.5),
        split_artifact=splits,
        seed=17,
        min_slice_size=30,
    )
    assert res["c_trial"] is None
    assert res["official_score"] is None
    assert res["c_registry_base"] > 0.70
    assert res["worst_drop"] >= 0.0
    assert "missing_block:extra_sig" in res["missing_block"]["scenarios"]
    assert res["missing_block"]["scenarios"]["missing_block:extra_sig"]["drop"] > 0.0
    assert len(res["measurement_noise"]["scenarios"]) == 2
    assert len(res["selection_slices"]["slices"]) >= 1
