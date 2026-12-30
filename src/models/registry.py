from typing import Sequence, Tuple

import numpy as np
import pandas as pd

from src.ensemble.blender import rank_average, rank_average_by_domain
from src.models.cox_ridge import CoxRidgeModel
from src.models.xgb_aft import XGBAFTModel
from src.models.xgb_cox import XGBCoxModel


class RegistryExpertModel:
    def __init__(
        self,
        weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
        random_state: int = 17,
        use_schema_preprocessor: bool = True,
    ) -> None:
        self.weights = tuple(float(w) for w in weights)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.models_ = []
        self.model_names_ = ("xgb_cox", "xgb_aft", "cox_l2")
        self.backends_ = {}
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
    ) -> "RegistryExpertModel":
        m_cox_gb = XGBCoxModel(
            n_estimators=80,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=20,
            subsample=0.8,
            l2_leaf=2.0,
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(X, event_times, event_observed)

        m_aft = XGBAFTModel(
            l2=1.0,
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(X, event_times, event_observed)

        m_cox_l2 = CoxRidgeModel(
            l2=0.5,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(X, event_times, event_observed)

        self.models_ = [m_cox_gb, m_aft, m_cox_l2]
        self.backends_ = {
            "xgb_cox": m_cox_gb.backend_,
            "xgb_aft": m_aft.backend_,
            "cox_l2": m_cox_l2.backend_,
        }
        parts = ",".join(f"{k}={v}" for k, v in self.backends_.items())
        self.backend_ = f"blend({parts})"
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("RegistryExpertModel must be fitted before predict")
        preds = [m.predict(X) for m in self.models_]
        return rank_average(preds, weights=self.weights)

    def predict_by_domain(self, X: pd.DataFrame, domains: Sequence) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("RegistryExpertModel must be fitted before predict")
        preds = [m.predict(X) for m in self.models_]
        return rank_average_by_domain(preds, domains=domains, weights=self.weights)
