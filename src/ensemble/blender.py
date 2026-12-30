from typing import Optional, Sequence

import numpy as np
from scipy.stats import rankdata


def _normalize_weights(n_models: int, weights: Optional[Sequence[float]]) -> np.ndarray:
    if weights is None:
        return np.ones(n_models, dtype=np.float64) / float(n_models)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (n_models,):
        raise ValueError("weights length must match prediction_list length")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be finite, non-negative, and sum to > 0")
    return w / float(np.sum(w))


def rank_average(
    prediction_list: Sequence[Sequence[float]],
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    if not prediction_list:
        raise ValueError("prediction_list must not be empty")

    arrays = [np.asarray(p, dtype=np.float64) for p in prediction_list]
    n_samples = arrays[0].shape[0]
    if n_samples == 0:
        raise ValueError("prediction arrays must not be empty")

    for arr in arrays:
        if arr.ndim != 1 or arr.shape[0] != n_samples:
            raise ValueError("all prediction arrays must be 1D with identical length")
        if not np.all(np.isfinite(arr)):
            raise ValueError("all prediction arrays must contain only finite values")

    w = _normalize_weights(len(arrays), weights)
    blended = np.zeros(n_samples, dtype=np.float64)
    for weight, arr in zip(w, arrays):
        ranks = (rankdata(arr, method="average") - 0.5) / float(n_samples)
        blended += weight * ranks
    return blended


def rank_normalize_within_domain(
    scores: Sequence[float],
    domains: Sequence,
) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    dom = np.asarray(domains)
    if arr.ndim != 1 or dom.ndim != 1 or arr.shape[0] != dom.shape[0]:
        raise ValueError("scores and domains must be 1D arrays of equal length")
    if arr.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores must contain only finite values")
    if dom.dtype.kind == "f" and np.any(np.isnan(dom)):
        raise ValueError("domains must not contain NaN")

    out = np.empty(arr.shape[0], dtype=np.float64)
    for d in np.unique(dom):
        mask = dom == d
        n_d = int(np.sum(mask))
        out[mask] = (rankdata(arr[mask], method="average") - 0.5) / float(n_d)
    return out


def rank_average_by_domain(
    prediction_list: Sequence[Sequence[float]],
    domains: Sequence,
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    if not prediction_list:
        raise ValueError("prediction_list must not be empty")
    dom = np.asarray(domains)
    if dom.ndim != 1:
        raise ValueError("domains must be a 1D array")
    n_samples = dom.shape[0]
    if n_samples == 0:
        raise ValueError("prediction arrays must not be empty")

    arrays = [np.asarray(p, dtype=np.float64) for p in prediction_list]
    for arr in arrays:
        if arr.ndim != 1 or arr.shape[0] != n_samples:
            raise ValueError("all prediction arrays must be 1D with identical length as domains")
        if not np.all(np.isfinite(arr)):
            raise ValueError("all prediction arrays must contain only finite values")

    w = _normalize_weights(len(arrays), weights)
    blended = np.zeros(n_samples, dtype=np.float64)
    for weight, arr in zip(w, arrays):
        blended += weight * rank_normalize_within_domain(arr, dom)
    return blended
