from typing import Optional

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from src.features.pipeline import TabularPreprocessor
from src.features.schema import SchemaAwarePreprocessor, load_feature_schema
from src.models.xgb_cox import _breslow_grad_hess, encode_cox_signed_target


def _make_lgbm_preprocessor(use_schema_preprocessor: bool):
    if use_schema_preprocessor:
        schema = load_feature_schema()
        return SchemaAwarePreprocessor(
            categorical_unknown_codes=schema.get("categorical_columns", {}),
            min_category_freq=10,
            max_missing_rate=0.98,
        )
    return TabularPreprocessor()


class LGBMCoxModel:
    def __init__(
        self,
        n_estimators: int = 90,
        learning_rate: float = 0.05,
        max_depth: int = 2,
        num_leaves: int = 4,
        min_samples_leaf: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.75,
        l2_leaf: float = 2.5,
        random_state: int = 29,
        use_schema_preprocessor: bool = True,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.num_leaves = int(num_leaves)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.l2_leaf = float(l2_leaf)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.preprocessor_ = None
        self._lgb_model = None
        self._trees = []
        self._tree_cols = []
        self._leaf_updates = []
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "LGBMCoxModel":
        _ = encode_cox_signed_target(event_times, event_observed)
        times = np.asarray(event_times, dtype=np.float64)
        events = np.asarray(event_observed, dtype=np.float64)
        if float(np.sum(events)) <= 0.0:
            raise ValueError("at least one observed event is required")

        sw_arr = None
        if sample_weight is not None:
            sw_arr = np.asarray(sample_weight, dtype=np.float64)
            if sw_arr.ndim != 1 or len(sw_arr) != len(times):
                raise ValueError("sample_weight must be a 1D array matching X length")
            if np.any(~np.isfinite(sw_arr)) or np.any(sw_arr < 0.0):
                raise ValueError("sample_weight must be finite and non-negative")

        self.preprocessor_ = _make_lgbm_preprocessor(self.use_schema_preprocessor)
        X_tr = self.preprocessor_.fit_transform(X)
        n_samples, n_features = X_tr.shape

        try:
            import lightgbm as lgb

            if n_features == 0:
                self._lgb_model = None
                self.backend_ = "lightgbm_breslow_cox"
                return self

            def _lgb_breslow_obj(y_true, y_pred, *args):
                f_vec = np.asarray(y_pred, dtype=np.float64).reshape(-1)
                _, grad, hess = _breslow_grad_hess(
                    f_vec,
                    times,
                    events,
                    sample_weight=sw_arr,
                )
                return grad, hess

            model = lgb.LGBMRegressor(
                objective=_lgb_breslow_obj,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                num_leaves=self.num_leaves,
                min_child_samples=min(self.min_samples_leaf, max(2, n_samples // 3)),
                subsample=self.subsample,
                subsample_freq=1,
                colsample_bytree=self.colsample_bytree,
                reg_lambda=self.l2_leaf,
                random_state=self.random_state,
                n_jobs=2,
                verbose=-1,
            )
            dummy_y = np.zeros(n_samples, dtype=np.float64)
            model.fit(X_tr, dummy_y)
            self._lgb_model = model
            self.backend_ = "lightgbm_breslow_cox"
            return self
        except Exception:
            pass

        self._lgb_model = None
        self._trees = []
        self._tree_cols = []
        self._leaf_updates = []
        if n_features == 0:
            self.backend_ = "sklearn_gb_cox_colsample_fallback"
            return self

        rng = np.random.default_rng(self.random_state)
        f = np.zeros(n_samples, dtype=np.float64)
        n_sub = max(2, min(n_samples, int(round(n_samples * self.subsample))))
        n_col = max(1, min(n_features, int(round(n_features * self.colsample_bytree))))
        n_events = float(np.sum(events))
        reg_term = self.l2_leaf / max(n_events, 1.0)

        for _ in range(self.n_estimators):
            _, grad, hess = _breslow_grad_hess(f, times, events, sample_weight=sw_arr)
            row_idx = (
                rng.choice(n_samples, size=n_sub, replace=False)
                if n_sub < n_samples
                else np.arange(n_samples)
            )
            col_idx = (
                np.sort(rng.choice(n_features, size=n_col, replace=False))
                if n_col < n_features
                else np.arange(n_features)
            )
            tree_seed = int(rng.integers(0, 2**31 - 1))
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                max_leaf_nodes=max(2, self.num_leaves),
                min_samples_leaf=min(self.min_samples_leaf, max(1, n_sub // 2)),
                random_state=tree_seed,
            )
            X_sub = X_tr[row_idx][:, col_idx]
            tree.fit(X_sub, -grad[row_idx])

            leaf_ids_all = tree.apply(X_tr[:, col_idx])
            leaf_ids_sub = leaf_ids_all[row_idx]
            grad_sub = grad[row_idx]
            hess_sub = hess[row_idx]

            updates = {}
            for lid in np.unique(leaf_ids_sub):
                mask = leaf_ids_sub == lid
                denom = float(np.sum(hess_sub[mask])) + reg_term
                raw_step = -float(np.sum(grad_sub[mask])) / max(denom, 1e-8)
                updates[int(lid)] = float(np.clip(raw_step, -2.0, 2.0))

            step_pred = np.array(
                [updates.get(int(lid), 0.0) for lid in leaf_ids_all],
                dtype=np.float64,
            )
            f += self.learning_rate * step_pred
            self._trees.append(tree)
            self._tree_cols.append(col_idx)
            self._leaf_updates.append(updates)

        self.backend_ = "sklearn_gb_cox_colsample_fallback"
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.backend_ == "unfitted" or self.preprocessor_ is None:
            raise RuntimeError("LGBMCoxModel must be fitted before predict")
        X_arr = self.preprocessor_.transform(X)
        if self.backend_ == "lightgbm_breslow_cox":
            if self._lgb_model is None or X_arr.shape[1] == 0:
                return np.zeros(len(X), dtype=np.float64)
            preds = np.asarray(self._lgb_model.predict(X_arr, raw_score=True), dtype=np.float64)
        else:
            preds = np.zeros(len(X), dtype=np.float64)
            for tree, col_idx, updates in zip(self._trees, self._tree_cols, self._leaf_updates):
                lids = tree.apply(X_arr[:, col_idx])
                step = np.array([updates.get(int(lid), 0.0) for lid in lids], dtype=np.float64)
                preds += self.learning_rate * step
        if not np.all(np.isfinite(preds)):
            raise ValueError("LGBMCoxModel produced non-finite predictions")
        return preds
