from typing import Sequence, Tuple

import numpy as np
import pandas as pd

from src.ensemble.blender import rank_average, rank_average_by_domain
from src.models.cox_ridge import CoxRidgeModel
from src.models.survival_forest import RandomSurvivalForestModel


def _augment_missingness(
    X: pd.DataFrame,
    drop_prob: float,
    seed: int,
) -> pd.DataFrame:
    if drop_prob <= 0.0 or X.empty:
        return X
    rng = np.random.default_rng(seed)
    X_aug = X.astype(np.float64).copy()
    mask = rng.uniform(size=X_aug.shape) < float(drop_prob)
    arr = X_aug.to_numpy(dtype=np.float64).copy()
    arr[mask] = np.nan
    return pd.DataFrame(arr, index=X.index, columns=X.columns)


class RobustExpertModel:
    def __init__(
        self,
        weights: Tuple[float, float] = (0.6, 0.4),
        missing_aug_prob: float = 0.15,
        random_state: int = 17,
        use_schema_preprocessor: bool = True,
    ) -> None:
        self.weights = tuple(float(w) for w in weights)
        self.missing_aug_prob = float(missing_aug_prob)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.models_ = []
        self.model_names_ = ("rsf", "cox_l2_aug")
        self.backends_ = {}
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
    ) -> "RobustExpertModel":
        m_rsf = RandomSurvivalForestModel(
            n_estimators=80,
            max_depth=4,
            min_samples_leaf=20,
            max_features="sqrt",
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(X, event_times, event_observed)

        X_aug = _augment_missingness(X, self.missing_aug_prob, self.random_state + 101)
        m_cox = CoxRidgeModel(
            l2=1.0,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(X_aug, event_times, event_observed)

        self.models_ = [m_rsf, m_cox]
        self.backends_ = {
            "rsf": m_rsf.backend_,
            "cox_l2_aug": m_cox.backend_,
        }
        parts = ",".join(f"{k}={v}" for k, v in self.backends_.items())
        self.backend_ = f"blend({parts})"
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("RobustExpertModel must be fitted before predict")
        preds = [m.predict(X) for m in self.models_]
        return rank_average(preds, weights=self.weights)

    def predict_by_domain(self, X: pd.DataFrame, domains: Sequence) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("RobustExpertModel must be fitted before predict")
        preds = [m.predict(X) for m in self.models_]
        return rank_average_by_domain(preds, domains=domains, weights=self.weights)
