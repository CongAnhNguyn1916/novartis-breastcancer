from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from src.ensemble.blender import rank_average
from src.validation.metrics import harrell_c_index


def generate_simplex_weights(
    n_models: int,
    step: float = 0.1,
) -> List[Tuple[float, ...]]:
    if n_models < 1 or n_models > 4:
        raise ValueError("n_models must be between 1 and 4")
    if step <= 0.0 or step > 1.0:
        raise ValueError("step must be in (0, 1]")
    total_units = int(round(1.0 / step))
    if abs(total_units * step - 1.0) > 1e-9:
        raise ValueError("step must evenly divide 1.0")

    results: List[Tuple[float, ...]] = []

    def _recurse(remaining_models: int, remaining_units: int, current: List[int]) -> None:
        if remaining_models == 1:
            results.append(tuple(round(u * step, 6) for u in current + [remaining_units]))
            return
        for u in range(remaining_units + 1):
            _recurse(remaining_models - 1, remaining_units - u, current + [u])

    _recurse(n_models, total_units, [])
    return results


def compute_spearman_matrix(
    prediction_list: Sequence[Sequence[float]],
) -> np.ndarray:
    m = len(prediction_list)
    if m == 0:
        raise ValueError("prediction_list must not be empty")
    mat = np.eye(m, dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            corr = spearmanr(prediction_list[i], prediction_list[j]).statistic
            val = float(corr) if np.isfinite(corr) else 0.0
            mat[i, j] = val
            mat[j, i] = val
    return mat


def optimize_rank_blend_weights(
    oof_list: Sequence[Sequence[float]],
    event_times,
    event_observed,
    step: float = 0.1,
) -> Dict[str, Any]:
    n_models = len(oof_list)
    if n_models == 0:
        raise ValueError("oof_list must not be empty")

    equal_w = tuple(1.0 / float(n_models) for _ in range(n_models))
    equal_pred = rank_average(oof_list, weights=equal_w)
    equal_c = harrell_c_index(event_times, event_observed, equal_pred)

    grid = generate_simplex_weights(n_models, step=step)
    best_w = equal_w
    best_c = equal_c
    for w in grid:
        blended = rank_average(oof_list, weights=w)
        score = harrell_c_index(event_times, event_observed, blended)
        if score > best_c + 1e-12:
            best_c = score
            best_w = w

    return {
        "best_weights": best_w,
        "best_c": float(best_c),
        "equal_weights": equal_w,
        "equal_c": float(equal_c),
        "spearman_matrix": compute_spearman_matrix(oof_list),
        "n_grid_evaluated": len(grid),
    }
