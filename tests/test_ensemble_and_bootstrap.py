import numpy as np
import pandas as pd
import pytest

from src.ensemble.optimize import (
    compute_spearman_matrix,
    generate_simplex_weights,
    optimize_rank_blend_weights,
)
from src.models.cox_ridge import CoxRidgeModel
from src.validation.bootstrap import paired_bootstrap_c_index_diff, paired_oof_bootstrap
from src.validation.cv import nested_cv_evaluate
from src.validation.splits import create_fixed_splits


def test_simplex_weights_and_spearman():
    grid2 = generate_simplex_weights(2, step=0.25)
    assert len(grid2) == 5
    for w in grid2:
        assert sum(w) == pytest.approx(1.0)
        assert all(x >= 0.0 for x in w)

    grid3 = generate_simplex_weights(3, step=0.1)
    assert len(grid3) == 66

    p1 = np.array([1.0, 2.0, 3.0, 4.0])
    p2 = np.array([4.0, 3.0, 2.0, 1.0])
    mat = compute_spearman_matrix([p1, p2])
    assert mat.shape == (2, 2)
    assert mat[0, 1] == pytest.approx(-1.0)


def test_optimize_rank_blend_weights_and_nested_cv():
    rng = np.random.default_rng(7)
    n = 150
    f1 = rng.normal(size=n)
    f2 = rng.normal(size=n)
    lin = 1.0 * f1 + 0.7 * f2
    u = np.clip(rng.uniform(size=n), 1e-6, 1.0 - 1e-6)
    event_t = -np.log(u) / np.exp(lin) * 150.0 + 100.0
    censor_t = rng.uniform(150.0, 450.0, size=n)
    times = np.minimum(event_t, censor_t)
    events = (event_t <= censor_t).astype(int)

    opt = optimize_rank_blend_weights(
        [f1, f2, -f1], times, events, step=0.25
    )
    assert opt["best_c"] >= opt["equal_c"]
    assert sum(opt["best_weights"]) == pytest.approx(1.0)

    df = pd.DataFrame({"f1": f1, "f2": f2, "PROGRESS": events, "PROGRESSDAY": times})
    splits = create_fixed_splits(df, n_folds=3, seeds=(17,), max_time_bins=2)
    res = nested_cv_evaluate(
        df=df,
        model_factories={
            "cox_a": lambda: CoxRidgeModel(l2=0.1),
            "cox_b": lambda: CoxRidgeModel(l2=10.0),
        },
        feature_cols=["f1", "f2"],
        split_artifact=splits,
        inner_n_folds=2,
        weight_step=0.25,
    )
    assert res["c_trial"] is None
    assert res["official_score"] is None
    assert "equal_blend" in res["summary"]
    assert "nested_opt_blend" in res["summary"]
    assert len(res["chosen_weights"]) == 3

    boot = paired_bootstrap_c_index_diff(
        times,
        events,
        res["oof_by_seed"]["nested_opt_blend"][17],
        res["oof_by_seed"]["cox_b"][17],
        n_boot=80,
        seed=17,
    )
    assert boot["n_valid_boot"] == 80
    assert boot["ci_95_low"] <= boot["mean_diff"] <= boot["ci_95_high"]

    oof_boot = paired_oof_bootstrap(
        df,
        res["oof_by_seed"]["nested_opt_blend"],
        res["oof_by_seed"]["cox_b"],
        splits,
        n_boot=60,
        seed=17,
    )
    assert oof_boot["n_valid_boot"] == 60
