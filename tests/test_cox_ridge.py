import numpy as np
import pandas as pd
import pytest

from src.data.paths import has_competition_data, resolve_data_dir
from src.features.pipeline import build_feature_matrix
from src.models.cox_ridge import CoxRidgeModel, cox_breslow_loss_and_grad
from src.validation.metrics import harrell_c_index


def test_cox_breslow_numerical_gradient_with_ties_and_censoring():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 5))
    times = rng.integers(1, 8, size=30).astype(float)
    events = rng.integers(0, 2, size=30).astype(float)
    events[:3] = 1.0
    beta = rng.normal(scale=0.3, size=5)
    l2 = 1.5

    _, analytic_grad = cox_breslow_loss_and_grad(beta, X, times, events, l2=l2)
    eps = 1e-6
    numeric_grad = np.zeros_like(beta)
    for j in range(len(beta)):
        b_plus = beta.copy()
        b_minus = beta.copy()
        b_plus[j] += eps
        b_minus[j] -= eps
        loss_plus, _ = cox_breslow_loss_and_grad(b_plus, X, times, events, l2=l2)
        loss_minus, _ = cox_breslow_loss_and_grad(b_minus, X, times, events, l2=l2)
        numeric_grad[j] = (loss_plus - loss_minus) / (2.0 * eps)

    max_err = float(np.max(np.abs(analytic_grad - numeric_grad)))
    assert max_err < 1e-6


def test_cox_ridge_synthetic_survival_and_edge_cases():
    rng = np.random.default_rng(99)
    n = 250
    X_arr = rng.normal(size=(n, 4))
    true_beta = np.array([1.2, -0.8, 0.5, 0.0])
    lin_pred = X_arr @ true_beta
    u = np.clip(rng.uniform(size=n), 1e-6, 1.0 - 1e-6)
    event_time = -np.log(u) / np.exp(lin_pred) * 100.0 + 1.0
    censor_time = rng.uniform(40.0, 250.0, size=n)
    observed_time = np.minimum(event_time, censor_time)
    events = (event_time <= censor_time).astype(int)

    df = pd.DataFrame(X_arr, columns=["x1", "x2", "x3", "x4"])
    df["const_col"] = 7.0
    df.loc[0, "x1"] = np.nan

    m1 = CoxRidgeModel(l2=0.1).fit(df, observed_time, events)
    m2 = CoxRidgeModel(l2=0.1).fit(df, observed_time, events)
    p1 = m1.predict(df)
    p2 = m2.predict(df)

    assert p1.shape == (n,)
    assert np.all(np.isfinite(p1))
    assert np.allclose(p1, p2)
    assert harrell_c_index(observed_time, events, p1) > 0.80


def test_cox_ridge_invalid_inputs():
    df = pd.DataFrame({"x1": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        CoxRidgeModel(l2=-1.0)
    with pytest.raises(ValueError):
        CoxRidgeModel(l2=1.0).fit(df, [0.0, 10.0, 20.0], [1, 0, 1])
    with pytest.raises(ValueError):
        CoxRidgeModel(l2=1.0).fit(df, [10.0, 20.0, 30.0], [0, 0, 0])
    with pytest.raises(ValueError):
        CoxRidgeModel(l2=1.0).fit(df, [10.0, 20.0, 30.0], [0.5, 1.0, 0.0])


def test_cox_ridge_real_data_smoke():
    data_dir = resolve_data_dir()
    if not has_competition_data(data_dir):
        pytest.skip("competition data not available")
    train_raw = pd.read_csv(data_dir / "train.csv")
    df, feat_cols = build_feature_matrix(train_raw, feature_mode="main")
    split = int(0.8 * len(df))
    model = CoxRidgeModel(l2=1.0).fit(
        df.iloc[:split][feat_cols],
        df.iloc[:split]["PROGRESSDAY"],
        df.iloc[:split]["PROGRESS"],
    )
    preds = model.predict(df.iloc[split:][feat_cols])
    assert preds.shape == (len(df) - split,)
    assert np.all(np.isfinite(preds))
    score = harrell_c_index(
        df.iloc[split:]["PROGRESSDAY"], df.iloc[split:]["PROGRESS"], preds
    )
    assert score > 0.55
