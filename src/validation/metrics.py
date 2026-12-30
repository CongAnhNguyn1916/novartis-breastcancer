from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


METRIC_ID = "harrell_c_index_breslow_v1"


def _validate_event_array(event_observed) -> np.ndarray:
    raw = np.asarray(event_observed)
    if raw.ndim != 1:
        raise ValueError("event_observed must be a 1D array")
    if raw.dtype == bool:
        return raw.astype(np.int64)
    if raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError("event_observed must contain only numeric binary values 0 or 1")
    as_float = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(as_float)):
        raise ValueError("event_observed must be finite and strictly in {0, 1}")
    if not np.all((as_float == 0.0) | (as_float == 1.0)):
        raise ValueError("event_observed must contain only values in {0, 1}")
    return as_float.astype(np.int64)


def _validate_float_vector(values, name: str, strictly_positive: bool = False) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be numeric")
    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if strictly_positive and not np.all(arr > 0.0):
        raise ValueError(f"{name} must be strictly positive")
    return arr


def harrell_c_index_with_counts(
    event_times,
    event_observed,
    risk_scores,
) -> Tuple[float, int, int]:
    times = _validate_float_vector(event_times, "event_times", strictly_positive=True)
    events = _validate_event_array(event_observed)
    scores = _validate_float_vector(risk_scores, "risk_scores", strictly_positive=False)

    if not (len(times) == len(events) == len(scores)):
        raise ValueError("event_times, event_observed, and risk_scores must share length")
    if len(times) < 2:
        raise ValueError("at least 2 observations are required to compute C-index")

    event_count = int(np.sum(events == 1))
    if event_count == 0:
        raise ValueError("no observed events available to compute C-index")

    concordant = 0.0
    comparable = 0
    n = len(times)

    for i in range(n):
        if events[i] != 1:
            continue
        t_i = times[i]
        s_i = scores[i]
        later = times > t_i
        if np.any(later):
            s_later = scores[later]
            comparable += int(s_later.size)
            concordant += float(np.sum(s_i > s_later))
            concordant += 0.5 * float(np.sum(s_i == s_later))

        tied_time = (times == t_i) & (events == 0)
        if np.any(tied_time):
            s_tied = scores[tied_time]
            comparable += int(s_tied.size)
            concordant += float(np.sum(s_i > s_tied))
            concordant += 0.5 * float(np.sum(s_i == s_tied))

    if comparable == 0:
        raise ValueError("no comparable pairs available to compute C-index")
    return float(concordant / float(comparable)), comparable, event_count


def harrell_c_index(event_times, event_observed, risk_scores) -> float:
    score, _, _ = harrell_c_index_with_counts(event_times, event_observed, risk_scores)
    return score


def _normalize_domain_values(domains) -> np.ndarray:
    arr = np.asarray(domains)
    if arr.ndim != 1:
        raise ValueError("domains must be a 1D array")
    if arr.dtype.kind == "f" and np.any(np.isnan(arr)):
        raise ValueError("domains must not contain NaN")
    if arr.dtype.kind == "f" and np.all(arr == np.floor(arr)):
        return arr.astype(np.int64)
    return arr


def domain_stratified_c_index(
    event_times,
    event_observed,
    risk_scores,
    domains,
    required_domains: Sequence[int] = (1, 2),
) -> Dict[str, Any]:
    times = _validate_float_vector(event_times, "event_times", strictly_positive=True)
    events = _validate_event_array(event_observed)
    scores = _validate_float_vector(risk_scores, "risk_scores", strictly_positive=False)
    dom = _normalize_domain_values(domains)

    if not (len(times) == len(events) == len(scores) == len(dom)):
        raise ValueError("event_times, event_observed, risk_scores, and domains must share length")

    req = list(required_domains)
    present = dom.tolist()
    all_domains = sorted(set(req) | set(present), key=lambda x: str(x))

    per_domain: Dict[Any, Optional[float]] = {}
    pair_counts: Dict[Any, int] = {}
    event_counts: Dict[Any, int] = {}
    patient_counts: Dict[Any, int] = {}

    for d in all_domains:
        mask = dom == d
        n_d = int(np.sum(mask))
        patient_counts[d] = n_d
        if n_d == 0:
            per_domain[d] = None
            pair_counts[d] = 0
            event_counts[d] = 0
            continue
        events_d = events[mask]
        event_counts[d] = int(np.sum(events_d == 1))
        if n_d < 2:
            per_domain[d] = None
            pair_counts[d] = 0
            continue
        try:
            c_d, pairs_d, ev_d = harrell_c_index_with_counts(
                times[mask], events_d, scores[mask]
            )
        except ValueError:
            per_domain[d] = None
            pair_counts[d] = 0
            continue
        per_domain[d] = c_d
        pair_counts[d] = pairs_d
        event_counts[d] = ev_d

    missing_domains: List[Any] = [d for d in req if per_domain.get(d) is None]
    mean_score: Optional[float]
    if missing_domains or not req:
        mean_score = None
    else:
        mean_score = float(np.mean([per_domain[d] for d in req]))

    return {
        "metric_id": METRIC_ID,
        "per_domain": per_domain,
        "pair_counts": pair_counts,
        "event_counts": event_counts,
        "patient_counts": patient_counts,
        "required_domains": req,
        "missing_domains": missing_domains,
        "mean": mean_score,
    }


def registry_only_c_index(
    event_times,
    event_observed,
    risk_scores,
    domains,
    registry_domain: int = 2,
) -> Dict[str, Any]:
    res = domain_stratified_c_index(
        event_times=event_times,
        event_observed=event_observed,
        risk_scores=risk_scores,
        domains=domains,
        required_domains=(registry_domain,),
    )
    return {
        "metric_id": METRIC_ID,
        "registry_domain": registry_domain,
        "c_registry": res["per_domain"].get(registry_domain),
        "c_trial": None,
        "official_score": None,
        "pair_count": res["pair_counts"].get(registry_domain, 0),
        "event_count": res["event_counts"].get(registry_domain, 0),
        "patient_count": res["patient_counts"].get(registry_domain, 0),
    }
