import math
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr

from src.features.pipeline import TabularPreprocessor
from src.features.schema import SchemaAwarePreprocessor, load_feature_schema


LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def encode_aft_bounds(event_times, event_observed) -> Tuple[np.ndarray, np.ndarray]:
    times = np.asarray(event_times, dtype=np.float64)
    events = np.asarray(event_observed, dtype=np.float64)
    if times.ndim != 1 or events.ndim != 1 or len(times) != len(events):
        raise ValueError("event_times and event_observed must be 1D arrays of equal length")
    if not np.all(np.isfinite(times)) or np.any(times <= 0.0):
        raise ValueError("event_times must be finite and strictly positive")
    if not np.all((events == 0.0) | (events == 1.0)):
        raise ValueError("event_observed must contain only 0 or 1")
    lower = times.copy()
    upper = np.where(events == 1.0, times, np.inf)
    return lower, upper


def _inverse_mills_ratio(u: np.ndarray) -> np.ndarray:
    log_phi = -0.5 * u * u - LOG_SQRT_2PI
    log_cdf = log_ndtr(u)
    return np.exp(np.clip(log_phi - log_cdf, -500.0, 50.0))


def aft_lognormal_loss_and_grad(
    params: np.ndarray,
    X: np.ndarray,
    event_times: np.ndarray,
    event_observed: np.ndarray,
    l2: float = 1.0,
) -> Tuple[float, np.ndarray]:
    p = X.shape[1]
    b0 = float(params[0])
    beta = np.asarray(params[1 : 1 + p], dtype=np.float64)
    log_sigma = float(np.clip(params[1 + p], -5.0, 5.0))
    sigma = math.exp(log_sigma)

    y = np.log(np.asarray(event_times, dtype=np.float64))
    events = np.asarray(event_observed, dtype=np.float64)
    n = float(len(y))

    mu = b0 + X @ beta
    z = (y - mu) / sigma

    ev_mask = events == 1.0
    cens_mask = ~ev_mask

    loss_i = np.zeros_like(y)
    g_z = np.zeros_like(y)

    if np.any(ev_mask):
        z_ev = z[ev_mask]
        loss_i[ev_mask] = y[ev_mask] + log_sigma + LOG_SQRT_2PI + 0.5 * z_ev * z_ev
        g_z[ev_mask] = z_ev

    if np.any(cens_mask):
        u = -z[cens_mask]
        loss_i[cens_mask] = -log_ndtr(u)
        g_z[cens_mask] = _inverse_mills_ratio(u)

    reg = 0.5 * float(l2) * float(np.dot(beta, beta))
    loss = float(np.mean(loss_i)) + reg

    grad_mu = -g_z / sigma
    grad_b0 = float(np.mean(grad_mu))
    grad_beta = (X.T @ grad_mu) / n + float(l2) * beta
    grad_log_sigma = float(np.mean(events - g_z * z))

    grad = np.empty_like(params, dtype=np.float64)
    grad[0] = grad_b0
    grad[1 : 1 + p] = grad_beta
    grad[1 + p] = grad_log_sigma
    return loss, grad


def _make_preprocessor(use_schema_preprocessor: bool):
    if use_schema_preprocessor:
        schema = load_feature_schema()
        return SchemaAwarePreprocessor(
            categorical_unknown_codes=schema.get("categorical_columns", {}),
            min_category_freq=10,
            max_missing_rate=0.98,
        )
    return TabularPreprocessor()


class LogNormalAFTModel:
    def __init__(
        self,
        l2: float = 1.0,
        max_iter: int = 500,
        tol: float = 1e-8,
        use_schema_preprocessor: bool = True,
    ) -> None:
        if l2 < 0.0:
            raise ValueError("l2 regularization must be non-negative")
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.preprocessor_ = _make_preprocessor(self.use_schema_preprocessor)
        self.intercept_: float = 0.0
        self.coef_: Optional[np.ndarray] = None
        self.log_sigma_: float = 0.0
        self.converged_: bool = False
        self.backend_: str = "scipy_lognormal_aft_fallback"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
    ) -> "LogNormalAFTModel":
        _ = encode_aft_bounds(event_times, event_observed)
        times = np.asarray(event_times, dtype=np.float64)
        events = np.asarray(event_observed, dtype=np.float64)
        X_scaled = self.preprocessor_.fit_transform(X)
        p = X_scaled.shape[1]

        init_b0 = float(np.mean(np.log(times)))
        init_log_sigma = float(np.clip(np.log(max(float(np.std(np.log(times))), 0.1)), -3.0, 3.0))
        params0 = np.zeros(p + 2, dtype=np.float64)
        params0[0] = init_b0
        params0[1 + p] = init_log_sigma

        bounds = [(None, None)] * (p + 1) + [(-4.0, 4.0)]
        res = minimize(
            fun=aft_lognormal_loss_and_grad,
            x0=params0,
            args=(X_scaled, times, events, self.l2),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": self.tol, "gtol": self.tol},
        )
        self.intercept_ = float(res.x[0])
        self.coef_ = np.asarray(res.x[1 : 1 + p], dtype=np.float64)
        self.log_sigma_ = float(res.x[1 + p])
        self.converged_ = bool(res.success)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("LogNormalAFTModel must be fitted before predict")
        X_scaled = self.preprocessor_.transform(X)
        mu = self.intercept_ + (X_scaled @ self.coef_ if self.coef_.size > 0 else 0.0)
        risk = np.asarray(-mu, dtype=np.float64)
        if not np.all(np.isfinite(risk)):
            raise ValueError("LogNormalAFTModel produced non-finite predictions")
        return risk


class XGBAFTModel:
    def __init__(
        self,
        l2: float = 1.0,
        n_estimators: int = 100,
        learning_rate: float = 0.05,
        max_depth: int = 2,
        aft_loss_distribution: str = "normal",
        aft_loss_distribution_scale: float = 1.0,
        random_state: int = 17,
        use_schema_preprocessor: bool = True,
    ) -> None:
        self.l2 = float(l2)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.aft_loss_distribution = aft_loss_distribution
        self.aft_loss_distribution_scale = float(aft_loss_distribution_scale)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self._model = None
        self.preprocessor_ = None
        self.backend_: str = "unfitted"

    def fit(self, X: pd.DataFrame, event_times, event_observed) -> "XGBAFTModel":
        lower, upper = encode_aft_bounds(event_times, event_observed)
        try:
            import xgboost as xgb

            self.preprocessor_ = _make_preprocessor(self.use_schema_preprocessor)
            X_tr = self.preprocessor_.fit_transform(X)
            if X_tr.shape[1] == 0:
                self._model = None
                self.backend_ = "xgboost"
                return self
            dtrain = xgb.DMatrix(X_tr)
            dtrain.set_float_info("label_lower_bound", np.asarray(lower, dtype=np.float32))
            dtrain.set_float_info("label_upper_bound", np.asarray(upper, dtype=np.float32))
            params = {
                "objective": "survival:aft",
                "eval_metric": "aft-nloglik",
                "aft_loss_distribution": self.aft_loss_distribution,
                "aft_loss_distribution_scale": self.aft_loss_distribution_scale,
                "max_depth": self.max_depth,
                "eta": self.learning_rate,
                "lambda": self.l2,
                "seed": self.random_state,
                "nthread": 2,
            }
            self._model = xgb.train(params, dtrain, num_boost_round=self.n_estimators)
            self.backend_ = "xgboost"
            return self
        except ImportError:
            fallback = LogNormalAFTModel(
                l2=self.l2,
                use_schema_preprocessor=self.use_schema_preprocessor,
            )
            fallback.fit(X, event_times, event_observed)
            self._model = fallback
            self.backend_ = fallback.backend_
            return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.backend_ == "unfitted":
            raise RuntimeError("XGBAFTModel must be fitted before predict")
        if self.backend_ == "xgboost":
            if self._model is None:
                return np.zeros(len(X), dtype=np.float64)
            import xgboost as xgb

            X_arr = self.preprocessor_.transform(X)
            mu = np.asarray(
                self._model.predict(xgb.DMatrix(X_arr), output_margin=True),
                dtype=np.float64,
            )
            risk = -mu
        else:
            if self._model is None:
                raise RuntimeError("XGBAFTModel must be fitted before predict")
            risk = np.asarray(self._model.predict(X), dtype=np.float64)
        if not np.all(np.isfinite(risk)):
            raise ValueError("XGBAFTModel produced non-finite predictions")
        return risk
