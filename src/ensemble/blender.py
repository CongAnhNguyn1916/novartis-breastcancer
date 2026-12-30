from typing import Optional, Sequence

import numpy as np
from scipy.stats import rankdata


def rank_average(
    prediction_list: Sequence[Sequence[float]],
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    if not prediction_list:
        raise ValueError("prediction_list must not be empty")

    arrays = [np.asarray(p, dtype=float) for p in prediction_list]
    n_samples = arrays[0].shape[0]
    if n_samples == 0:
        raise ValueError("prediction arrays must not be empty")

    for arr in arrays:
        if arr.ndim != 1 or arr.shape[0] != n_samples:
            raise ValueError("all prediction arrays must be 1D with identical length")
        if not np.all(np.isfinite(arr)):
            raise ValueError("all prediction arrays must contain only finite values")

    if weights is None:
        w = np.ones(len(arrays), dtype=float) / float(len(arrays))
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != (len(arrays),):
            raise ValueError("weights length must match prediction_list length")
        if not np.all(np.isfinite(w)) or np.any(w < 0) or float(np.sum(w)) <= 0.0:
            raise ValueError("weights must be finite, non-negative, and sum to > 0")
        w = w / float(np.sum(w))

    blended = np.zeros(n_samples, dtype=float)
    for weight, arr in zip(w, arrays):
        ranks = rankdata(arr, method="average") / float(n_samples)
        blended += weight * ranks
    return blended
