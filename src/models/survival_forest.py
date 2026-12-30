from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from src.features.pipeline import TabularPreprocessor
from src.features.schema import SchemaAwarePreprocessor, load_feature_schema


def _nelson_aalen_on_grid(
    times: np.ndarray,
    events: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    chf = np.zeros(len(grid), dtype=np.float64)
    ev_times = times[events == 1]
    if ev_times.size == 0:
        return chf
    unique_ev, d_counts = np.unique(ev_times, return_counts=True)
    order = np.argsort(unique_ev)
    unique_ev = unique_ev[order]
    d_counts = d_counts[order].astype(np.float64)
    at_risk = np.array([float(np.sum(times >= u)) for u in unique_ev], dtype=np.float64)
    inc = d_counts / np.maximum(at_risk, 1.0)
    cum = np.cumsum(inc)

    idx = np.searchsorted(unique_ev, grid, side="right") - 1
    valid = idx >= 0
    chf[valid] = cum[idx[valid]]
    return chf


def _make_preprocessor(use_schema_preprocessor: bool):
    if use_schema_preprocessor:
        schema = load_feature_schema()
        return SchemaAwarePreprocessor(
            categorical_unknown_codes=schema.get("categorical_columns", {}),
            min_category_freq=10,
            max_missing_rate=0.98,
        )
    return TabularPreprocessor()


class RandomSurvivalForestModel:
    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 4,
        min_samples_leaf: int = 20,
        max_features: Optional[Union[str, float, int]] = "sqrt",
        n_time_grid: int = 25,
        random_state: int = 17,
        use_schema_preprocessor: bool = True,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.n_time_grid = int(n_time_grid)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.preprocessor_ = _make_preprocessor(self.use_schema_preprocessor)
        self.time_grid_: Optional[np.ndarray] = None
        self.trees_: List[DecisionTreeRegressor] = []
        self.leaf_scores_: List[Dict[int, float]] = []
        self.default_score_: float = 0.0
        self._sksurv_model = None
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
    ) -> "RandomSurvivalForestModel":
        times = np.asarray(event_times, dtype=np.float64)
        events = np.asarray(event_observed, dtype=np.int64)
        if np.any(times <= 0.0) or not np.all(np.isfinite(times)):
            raise ValueError("event_times must be finite and strictly positive")
        if not np.all((events == 0) | (events == 1)):
            raise ValueError("event_observed must contain only 0 or 1")
        if np.sum(events) == 0:
            raise ValueError("at least one observed event is required")

        X_tr = self.preprocessor_.fit_transform(X)
        try:
            from sksurv.ensemble import RandomSurvivalForest

            y_struct = np.array(
                [(bool(e), float(t)) for e, t in zip(events, times)],
                dtype=[("event", bool), ("time", float)],
            )
            model = RandomSurvivalForest(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=self.random_state,
                n_jobs=2,
            )
            model.fit(X_tr, y_struct)
            self._sksurv_model = model
            self.backend_ = "sksurv"
            return self
        except ImportError:
            pass

        ev_times = times[events == 1]
        qs = np.linspace(0.05, 0.95, self.n_time_grid)
        grid = np.unique(np.quantile(ev_times, qs))
        self.time_grid_ = grid
        global_chf = _nelson_aalen_on_grid(times, events, grid)
        self.default_score_ = float(np.sum(global_chf))

        log_t = np.log(times)
        risk_proxy = (float(np.max(log_t)) - log_t) + 0.5 * events.astype(np.float64)

        rng = np.random.default_rng(self.random_state)
        n_samples = X_tr.shape[0]
        self.trees_ = []
        self.leaf_scores_ = []

        for _ in range(self.n_estimators):
            bag_idx = rng.integers(0, n_samples, size=n_samples)
            tree_seed = int(rng.integers(0, 2**31 - 1))
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=min(self.min_samples_leaf, max(1, n_samples // 4)),
                max_features=self.max_features,
                random_state=tree_seed,
            )
            tree.fit(X_tr[bag_idx], risk_proxy[bag_idx])
            leaf_ids = tree.apply(X_tr[bag_idx])
            t_bag = times[bag_idx]
            e_bag = events[bag_idx]
            score_map: Dict[int, float] = {}
            for lid in np.unique(leaf_ids):
                mask = leaf_ids == lid
                chf = _nelson_aalen_on_grid(t_bag[mask], e_bag[mask], grid)
                score_map[int(lid)] = float(np.sum(chf))
            self.trees_.append(tree)
            self.leaf_scores_.append(score_map)

        self.backend_ = "nelson_aalen_forest_fallback"
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.backend_ == "unfitted":
            raise RuntimeError("RandomSurvivalForestModel must be fitted before predict")
        X_arr = self.preprocessor_.transform(X)
        if self.backend_ == "sksurv":
            preds = np.asarray(self._sksurv_model.predict(X_arr), dtype=np.float64)
        else:
            preds = np.zeros(len(X), dtype=np.float64)
            if not self.trees_:
                return np.full(len(X), self.default_score_, dtype=np.float64)
            for tree, score_map in zip(self.trees_, self.leaf_scores_):
                lids = tree.apply(X_arr)
                preds += np.array(
                    [score_map.get(int(lid), self.default_score_) for lid in lids],
                    dtype=np.float64,
                )
            preds /= float(len(self.trees_))
        if not np.all(np.isfinite(preds)):
            raise ValueError("RandomSurvivalForestModel produced non-finite predictions")
        return preds
