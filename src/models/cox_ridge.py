from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.features.pipeline import TabularPreprocessor
from src.features.schema import SchemaAwarePreprocessor, load_feature_schema


def cox_breslow_loss_and_grad(
    beta: np.ndarray,
    X: np.ndarray,
    event_times: np.ndarray,
    event_observed: np.ndarray,
    l2: float = 1.0,
) -> Tuple[float, np.ndarray]:
    b = np.asarray(beta, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    times = np.asarray(event_times, dtype=np.float64)
    events = np.asarray(event_observed, dtype=np.float64)

    n_events = float(np.sum(events))
    if n_events <= 0.0:
        raise ValueError("at least one observed event is required for Cox partial likelihood")

    order = np.argsort(-times, kind="mergesort")
    t_sorted = times[order]
    e_sorted = events[order]
    X_sorted = X_arr[order]

    f = X_sorted @ b
    f_max = float(np.max(f))
    f_shifted = np.clip(f - f_max, -500.0, 0.0)
    w = np.exp(f_shifted)

    _, group_idx = np.unique(-t_sorted, return_inverse=True)
    n_groups = int(group_idx[-1]) + 1

    r_g = np.bincount(group_idx, weights=w, minlength=n_groups)
    d_g = np.bincount(group_idx, weights=e_sorted, minlength=n_groups)
    s_g = np.cumsum(r_g)

    ev_mask = d_g > 0.0
    log_s_term = float(np.sum(d_g[ev_mask] * np.log(np.maximum(s_g[ev_mask], 1e-300))))
    lin_term = float(np.sum(e_sorted * f_shifted))
    reg_term = 0.5 * float(l2) * float(np.dot(b, b))
    loss = (log_s_term - lin_term) / n_events + reg_term

    hazard_inc = np.zeros(n_groups, dtype=np.float64)
    hazard_inc[ev_mask] = d_g[ev_mask] / np.maximum(s_g[ev_mask], 1e-300)
    cum_hazard_factor = np.cumsum(hazard_inc[::-1])[::-1]

    grad_f = (w * cum_hazard_factor[group_idx] - e_sorted) / n_events
    grad_beta = X_sorted.T @ grad_f + float(l2) * b
    return float(loss), grad_beta


class CoxRidgeModel:
    def __init__(
        self,
        l2: float = 1.0,
        max_iter: int = 500,
        tol: float = 1e-8,
        use_schema_preprocessor: bool = False,
        min_category_freq: int = 10,
        max_missing_rate: float = 0.98,
        add_missing_indicators: bool = False,
    ) -> None:
        if l2 < 0.0:
            raise ValueError("l2 regularization must be non-negative")
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.min_category_freq = int(min_category_freq)
        self.max_missing_rate = float(max_missing_rate)
        self.add_missing_indicators = bool(add_missing_indicators)
        if self.use_schema_preprocessor:
            schema = load_feature_schema()
            self.preprocessor_ = SchemaAwarePreprocessor(
                categorical_unknown_codes=schema.get("categorical_columns", {}),
                min_category_freq=self.min_category_freq,
                max_missing_rate=self.max_missing_rate,
                add_missing_indicators=self.add_missing_indicators,
            )
        else:
            self.preprocessor_ = TabularPreprocessor()
        self.coef_: Optional[np.ndarray] = None
        self.n_iter_: int = 0
        self.converged_: bool = False
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
    ) -> "CoxRidgeModel":
        times = np.asarray(event_times, dtype=np.float64)
        events = np.asarray(event_observed, dtype=np.float64)
        if np.any(times <= 0.0) or not np.all(np.isfinite(times)):
            raise ValueError("event_times must be finite and strictly positive")
        if not np.all((events == 0.0) | (events == 1.0)):
            raise ValueError("event_observed must contain only 0 or 1")
        if np.sum(events) <= 0.0:
            raise ValueError("at least one observed event is required")

        X_scaled = self.preprocessor_.fit_transform(X)
        n_features = X_scaled.shape[1]
        if n_features == 0:
            self.coef_ = np.zeros(0, dtype=np.float64)
            self.converged_ = True
            self.backend_ = "scipy_cox_breslow_l2"
            return self

        if self.use_schema_preprocessor:
            X_active = X_scaled
            active = np.ones(n_features, dtype=bool)
        else:
            active = self.preprocessor_.active_mask_
            if active is None or not np.any(active):
                self.coef_ = np.zeros(n_features, dtype=np.float64)
                self.converged_ = True
                self.backend_ = "scipy_cox_breslow_l2"
                return self
            X_active = X_scaled[:, active]

        beta0 = np.zeros(X_active.shape[1], dtype=np.float64)
        result = minimize(
            fun=cox_breslow_loss_and_grad,
            x0=beta0,
            args=(X_active, times, events, self.l2),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": self.tol, "gtol": self.tol},
        )
        full_coef = np.zeros(n_features, dtype=np.float64)
        full_coef[active] = result.x
        self.coef_ = full_coef
        self.n_iter_ = int(getattr(result, "nit", 0))
        self.converged_ = bool(result.success)
        self.backend_ = "scipy_cox_breslow_l2"
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("CoxRidgeModel must be fitted before predict")
        X_scaled = self.preprocessor_.transform(X)
        if self.coef_.size == 0:
            return np.zeros(len(X), dtype=np.float64)
        preds = np.asarray(X_scaled @ self.coef_, dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise ValueError("CoxRidgeModel produced non-finite predictions")
        return preds
