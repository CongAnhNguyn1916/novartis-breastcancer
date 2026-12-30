import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.features.pipeline import TabularPreprocessor


class RidgeSurvivalRiskModel:
    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = float(alpha)
        self.preprocessor_ = TabularPreprocessor()
        self.model_ = Ridge(alpha=self.alpha)
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
    ) -> "RidgeSurvivalRiskModel":
        times = np.asarray(event_times, dtype=float)
        events = np.asarray(event_observed, dtype=float)
        clipped_times = np.maximum(times, 1.0)
        log_times = np.log(clipped_times)
        max_log_time = float(np.max(log_times))
        risk_target = (max_log_time - log_times) + 0.5 * events
        sample_weight = np.where(events > 0.5, 1.0, 0.5)

        X_scaled = self.preprocessor_.fit_transform(X)
        self.model_.fit(X_scaled, risk_target, sample_weight=sample_weight)
        self.backend_ = "sklearn_ridge_proxy"
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_scaled = self.preprocessor_.transform(X)
        preds = np.asarray(self.model_.predict(X_scaled), dtype=float)
        return preds
