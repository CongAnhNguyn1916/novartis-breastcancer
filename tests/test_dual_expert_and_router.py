import numpy as np
import pandas as pd
import pytest

from src.ensemble.blender import rank_average_by_domain, rank_normalize_within_domain
from src.models.registry import RegistryExpertModel
from src.models.router import DomainRouter
from src.models.trial import RobustExpertModel
from src.validation.metrics import harrell_c_index


class _ConstModel:
    def __init__(self, offset: float = 0.0):
        self.offset = float(offset)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["x"].to_numpy(dtype=np.float64) + self.offset


def test_rank_average_by_domain_independence():
    p1 = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    p2 = np.array([1.0, 3.0, 2.0, 30.0, 10.0, 20.0])
    dom = np.array([1, 1, 1, 2, 2, 2])
    full = rank_average_by_domain([p1, p2], dom, weights=[0.5, 0.5])

    p1_mod = p1.copy()
    p2_mod = p2.copy()
    p1_mod[:3] = [999.0, -500.0, 12345.0]
    p2_mod[:3] = [-100.0, 100.0, 0.0]
    full_mod = rank_average_by_domain([p1_mod, p2_mod], dom, weights=[0.5, 0.5])
    np.testing.assert_array_equal(full[3:], full_mod[3:])

    only_d2 = rank_average_by_domain([p1[3:], p2[3:]], dom[3:], weights=[0.5, 0.5])
    np.testing.assert_array_equal(full[3:], only_d2)


def test_domain_router_mixed_single_reordered_and_rollback():
    reg = _ConstModel(offset=0.0)
    trial = _ConstModel(offset=100.0)
    router = DomainRouter(registry_expert=reg, trial_expert=trial, mode="routed")

    df = pd.DataFrame({"STUDYTYPE": [2, 1, 2, 1, 2], "x": [3.0, 1.0, 1.0, 5.0, 2.0]})
    preds = router.predict(df)
    assert preds.shape == (5,)
    assert np.all(np.isfinite(preds))
    assert preds[0] > preds[4] > preds[2]
    assert preds[3] > preds[1]

    rev = df.iloc[::-1].reset_index(drop=True)
    preds_rev = router.predict(rev)
    np.testing.assert_allclose(preds_rev, preds[::-1])

    single_pt = pd.DataFrame({"STUDYTYPE": [1], "x": [42.0]})
    p_single = router.predict(single_pt)
    assert p_single.tolist() == pytest.approx([0.5])

    only_reg = pd.DataFrame({"STUDYTYPE": [2, 2], "x": [10.0, 20.0]})
    assert router.predict(only_reg).shape == (2,)

    shared_router = DomainRouter(registry_expert=reg, trial_expert=trial, mode="shared")
    assert np.allclose(shared_router.predict(df), router.predict(df))

    bad_dom = pd.DataFrame({"STUDYTYPE": [2, 9], "x": [1.0, 2.0]})
    with pytest.raises(ValueError):
        router.predict(bad_dom)

    with pytest.raises(ValueError):
        rank_normalize_within_domain([1.0, 2.0], [1.0, np.nan])


def test_registry_and_robust_experts_synthetic():
    rng = np.random.default_rng(21)
    n = 180
    X_arr = rng.normal(size=(n, 4))
    lin = 1.0 * X_arr[:, 0] - 0.8 * X_arr[:, 1] + 0.5 * X_arr[:, 2]
    u = np.clip(rng.uniform(size=n), 1e-6, 1.0 - 1e-6)
    event_t = -np.log(u) / np.exp(lin) * 150.0 + 100.0
    censor_t = rng.uniform(140.0, 400.0, size=n)
    times = np.minimum(event_t, censor_t)
    events = (event_t <= censor_t).astype(int)
    df = pd.DataFrame(X_arr, columns=["a", "b", "c", "d"])

    reg = RegistryExpertModel(random_state=17).fit(df.iloc[:120], times[:120], events[:120])
    rob = RobustExpertModel(random_state=17).fit(df.iloc[:120], times[:120], events[:120])
    p_reg = reg.predict(df.iloc[120:])
    p_rob = rob.predict(df.iloc[120:])
    assert np.all(np.isfinite(p_reg))
    assert np.all(np.isfinite(p_rob))
    assert harrell_c_index(times[120:], events[120:], p_reg) > 0.72
    assert harrell_c_index(times[120:], events[120:], p_rob) > 0.72
