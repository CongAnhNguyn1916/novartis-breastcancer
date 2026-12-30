import numpy as np
import pandas as pd
import pytest

from src.models.survival_forest import RandomSurvivalForestModel
from src.models.xgb_aft import (
    XGBAFTModel,
    aft_lognormal_loss_and_grad,
    encode_aft_bounds,
)
from src.models.xgb_cox import (
    GradientBoostedCoxModel,
    XGBCoxModel,
    encode_cox_signed_target,
)
from src.validation.metrics import harrell_c_index


def _make_survival_dataset(n: int = 240, seed: int = 123):
    rng = np.random.default_rng(seed)
    X_arr = rng.normal(size=(n, 4))
    beta = np.array([1.1, -0.9, 0.5, 0.0])
    lin = X_arr @ beta
    u = np.clip(rng.uniform(size=n), 1e-6, 1.0 - 1e-6)
    event_t = -np.log(u) / np.exp(lin) * 120.0 + 10.0
    censor_t = rng.uniform(50.0, 260.0, size=n)
    times = np.minimum(event_t, censor_t)
    events = (event_t <= censor_t).astype(int)
    df = pd.DataFrame(X_arr, columns=["f1", "f2", "f3", "f4"])
    df.loc[0, "f1"] = np.nan
    return df, times, events


def test_target_encoders():
    signed = encode_cox_signed_target([10.0, 20.0, 30.0], [1, 0, 1])
    assert signed.tolist() == [10.0, -20.0, 30.0]

    lower, upper = encode_aft_bounds([10.0, 20.0, 30.0], [1, 0, 1])
    assert lower.tolist() == [10.0, 20.0, 30.0]
    assert upper[0] == 10.0 and np.isinf(upper[1]) and upper[2] == 30.0

    with pytest.raises(ValueError):
        encode_cox_signed_target([0.0, 10.0], [1, 0])
    with pytest.raises(ValueError):
        encode_aft_bounds([10.0, 20.0], [0.5, 1.0])


def test_aft_lognormal_numerical_gradient():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(35, 4))
    times = rng.uniform(5.0, 150.0, size=35)
    events = rng.integers(0, 2, size=35).astype(float)
    events[:4] = 1.0
    params = np.array([3.5, 0.2, -0.3, 0.1, 0.05, 0.1])
    l2 = 0.8

    _, analytic = aft_lognormal_loss_and_grad(params, X, times, events, l2=l2)
    eps = 1e-6
    numeric = np.zeros_like(params)
    for j in range(len(params)):
        p_plus = params.copy()
        p_minus = params.copy()
        p_plus[j] += eps
        p_minus[j] -= eps
        lp, _ = aft_lognormal_loss_and_grad(p_plus, X, times, events, l2=l2)
        lm, _ = aft_lognormal_loss_and_grad(p_minus, X, times, events, l2=l2)
        numeric[j] = (lp - lm) / (2.0 * eps)

    assert float(np.max(np.abs(analytic - numeric))) < 1e-6


def test_model_zoo_direction_determinism_and_early_stopping():
    df, times, events = _make_survival_dataset(260, seed=55)
    split = 180
    X_tr, t_tr, e_tr = df.iloc[:split], times[:split], events[:split]
    X_va, t_va, e_va = df.iloc[split:], times[split:], events[split:]

    gb1 = XGBCoxModel(n_estimators=60, learning_rate=0.06, max_depth=2, random_state=17).fit(
        X_tr, t_tr, e_tr
    )
    gb2 = XGBCoxModel(n_estimators=60, learning_rate=0.06, max_depth=2, random_state=17).fit(
        X_tr, t_tr, e_tr
    )
    p_gb1 = gb1.predict(X_va)
    assert np.all(np.isfinite(p_gb1))
    assert np.allclose(p_gb1, gb2.predict(X_va))
    assert harrell_c_index(t_va, e_va, p_gb1) > 0.78

    es_model = GradientBoostedCoxModel(
        n_estimators=80,
        learning_rate=0.08,
        early_stopping_rounds=10,
        random_state=17,
    ).fit(X_tr, t_tr, e_tr, val_data=(X_va, t_va, e_va))
    assert 1 <= es_model.best_n_estimators_ <= 80

    aft = XGBAFTModel(l2=0.1).fit(X_tr, t_tr, e_tr)
    p_aft = aft.predict(X_va)
    assert np.all(np.isfinite(p_aft))
    assert harrell_c_index(t_va, e_va, p_aft) > 0.78

    rsf = RandomSurvivalForestModel(n_estimators=60, max_depth=4, min_samples_leaf=15, random_state=17).fit(
        X_tr, t_tr, e_tr
    )
    p_rsf = rsf.predict(X_va)
    assert np.all(np.isfinite(p_rsf))
    assert harrell_c_index(t_va, e_va, p_rsf) > 0.75
