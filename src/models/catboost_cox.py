from typing import Optional

import numpy as np
import pandas as pd

from src.features.pipeline import TabularPreprocessor
from src.features.schema import SchemaAwarePreprocessor, load_feature_schema
from src.models.smooth_cindex import SmoothCIndexModel
from src.models.xgb_cox import encode_cox_signed_target


def _make_catboost_preprocessor(use_schema_preprocessor: bool):
    if use_schema_preprocessor:
        schema = load_feature_schema()
        return SchemaAwarePreprocessor(
            categorical_unknown_codes=schema.get("categorical_columns", {}),
            min_category_freq=10,
            max_missing_rate=0.98,
        )
    return TabularPreprocessor()


class CatBoostSurvivalModel:
    def __init__(
        self,
        n_estimators: int = 120,
        learning_rate: float = 0.04,
        depth: int = 3,
        l2_leaf_reg: float = 5.0,
        random_state: int = 37,
        use_schema_preprocessor: bool = True,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.depth = int(depth)
        self.l2_leaf_reg = float(l2_leaf_reg)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.preprocessor_ = None
        self._cb_model = None
        self._fallback_model: Optional[SmoothCIndexModel] = None
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "CatBoostSurvivalModel":
        signed_y = encode_cox_signed_target(event_times, event_observed)
        events = np.asarray(event_observed, dtype=np.int64)
        if int(np.sum(events)) <= 0:
            raise ValueError("at least one observed event is required")

        sw_arr = None
        if sample_weight is not None:
            sw_arr = np.asarray(sample_weight, dtype=np.float64)
            if sw_arr.ndim != 1 or len(sw_arr) != len(signed_y):
                raise ValueError("sample_weight must be a 1D array matching X length")
            if np.any(~np.isfinite(sw_arr)) or np.any(sw_arr < 0.0):
                raise ValueError("sample_weight must be finite and non-negative")

        try:
            from catboost import CatBoostRegressor

            self.preprocessor_ = _make_catboost_preprocessor(self.use_schema_preprocessor)
            X_tr = self.preprocessor_.fit_transform(X)
            if X_tr.shape[1] == 0:
                self._cb_model = None
                self.backend_ = "catboost_cox"
                return self

            model = CatBoostRegressor(
                loss_function="Cox",
                iterations=self.n_estimators,
                learning_rate=self.learning_rate,
                depth=self.depth,
                l2_leaf_reg=self.l2_leaf_reg,
                random_seed=self.random_state,
                thread_count=2,
                verbose=False,
                allow_writing_files=False,
            )
            model.fit(X_tr, signed_y, sample_weight=sw_arr)
            self._cb_model = model
            self._fallback_model = None
            self.backend_ = "catboost_cox"
            return self
        except Exception:
            fallback = SmoothCIndexModel(
                l2=3.0,
                scale=0.8,
                use_schema_preprocessor=self.use_schema_preprocessor,
            )
            fallback.fit(X, event_times, event_observed, sample_weight=sw_arr)
            self._fallback_model = fallback
            self._cb_model = None
            self.backend_ = "scipy_smooth_cindex_fallback"
            return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.backend_ == "unfitted":
            raise RuntimeError("CatBoostSurvivalModel must be fitted before predict")
        if self.backend_ == "catboost_cox":
            if self._cb_model is None or self.preprocessor_ is None:
                return np.zeros(len(X), dtype=np.float64)
            X_arr = self.preprocessor_.transform(X)
            if X_arr.shape[1] == 0:
                return np.zeros(len(X), dtype=np.float64)
            preds = np.asarray(self._cb_model.predict(X_arr), dtype=np.float64)
        else:
            if self._fallback_model is None:
                raise RuntimeError("CatBoostSurvivalModel fallback missing")
            preds = np.asarray(self._fallback_model.predict(X), dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise ValueError("CatBoostSurvivalModel produced non-finite predictions")
        return preds
