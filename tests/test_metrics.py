import numpy as np
import pytest

from src.validation.metrics import (
    METRIC_ID,
    domain_stratified_c_index,
    harrell_c_index,
    harrell_c_index_with_counts,
    registry_only_c_index,
)


def _reference_c_index(times, events, scores):
    concordant = 0.0
    comparable = 0
    n = len(times)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if events[i] == 1 and (times[i] < times[j] or (times[i] == times[j] and events[j] == 0)):
                comparable += 1
                if scores[i] > scores[j]:
                    concordant += 1.0
                elif scores[i] == scores[j]:
                    concordant += 0.5
    return concordant / comparable


def test_exact_known_cases_and_ties():
    times = np.array([10.0, 20.0, 30.0, 40.0])
    events = np.array([1, 1, 1, 1])

    assert harrell_c_index(times, events, [4.0, 3.0, 2.0, 1.0]) == pytest.approx(1.0)
    assert harrell_c_index(times, events, [1.0, 2.0, 3.0, 4.0]) == pytest.approx(0.0)
    assert harrell_c_index(times, events, [2.0, 2.0, 2.0, 2.0]) == pytest.approx(0.5)

    same_day_t = np.array([10.0, 10.0, 20.0])
    same_day_e = np.array([1, 0, 0])
    c, pairs, ev_cnt = harrell_c_index_with_counts(same_day_t, same_day_e, [0.9, 0.5, 0.1])
    assert c == pytest.approx(1.0)
    assert pairs == 2
    assert ev_cnt == 1


def test_rejects_invalid_inputs_before_casting():
    with pytest.raises(ValueError):
        harrell_c_index([10.0, 20.0], [0.5, 1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        harrell_c_index([10.0, 20.0], [2, 0], [1.0, 2.0])
    with pytest.raises(ValueError):
        harrell_c_index([10.0, 20.0], [np.nan, 1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        harrell_c_index([0.0, 10.0], [1, 0], [1.0, 0.5])
    with pytest.raises(ValueError):
        harrell_c_index([-5.0, 10.0], [1, 0], [1.0, 0.5])
    with pytest.raises(ValueError):
        harrell_c_index([[10.0, 20.0]], [[1, 0]], [[1.0, 0.5]])
    with pytest.raises(ValueError):
        harrell_c_index([10.0, 20.0], [1, 0], [1.0])
    with pytest.raises(ValueError):
        harrell_c_index([10.0, 20.0, 30.0], [0, 0, 0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        harrell_c_index([10.0, 20.0], [0, 1], [1.0, 2.0])


def test_random_fixtures_match_reference_loop():
    rng = np.random.default_rng(12345)
    for _ in range(100):
        n = int(rng.integers(5, 35))
        times = rng.integers(1, 10, size=n).astype(float)
        events = rng.integers(0, 2, size=n)
        if np.sum(events) == 0:
            events[0] = 1
        scores = rng.integers(0, 5, size=n).astype(float)
        try:
            ref = _reference_c_index(times, events, scores)
        except ZeroDivisionError:
            with pytest.raises(ValueError):
                harrell_c_index(times, events, scores)
            continue
        actual = harrell_c_index(times, events, scores)
        assert abs(actual - ref) < 1e-8


def test_domain_stratified_missing_domain_and_shift_invariance():
    times = np.array([10.0, 20.0, 30.0, 15.0, 25.0, 35.0])
    events = np.array([1, 1, 0, 1, 1, 0])
    scores = np.array([0.9, 0.6, 0.2, 0.8, 0.5, 0.1])
    domains_both = np.array([1, 1, 1, 2, 2, 2])

    res = domain_stratified_c_index(times, events, scores, domains_both, required_domains=(1, 2))
    assert res["metric_id"] == METRIC_ID
    assert res["missing_domains"] == []
    assert res["per_domain"][1] == pytest.approx(1.0)
    assert res["per_domain"][2] == pytest.approx(1.0)
    assert res["mean"] == pytest.approx(1.0)

    shifted = scores.copy()
    shifted[domains_both == 1] += 100.0
    res_shifted = domain_stratified_c_index(times, events, shifted, domains_both)
    assert res_shifted["per_domain"] == res["per_domain"]
    assert res_shifted["mean"] == pytest.approx(res["mean"])

    domains_only_reg = np.array([2, 2, 2, 2, 2, 2])
    res_missing = domain_stratified_c_index(times, events, scores, domains_only_reg)
    assert res_missing["per_domain"][1] is None
    assert res_missing["missing_domains"] == [1]
    assert res_missing["mean"] is None

    reg_only = registry_only_c_index(times, events, scores, domains_only_reg)
    assert reg_only["c_trial"] is None
    assert reg_only["official_score"] is None
    assert reg_only["c_registry"] is not None
