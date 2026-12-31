from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit

from src.features.pipeline import TabularPreprocessor
from src.features.schema import SchemaAwarePreprocessor, load_feature_schema


def _make_smooth_preprocessor(use_schema_preprocessor: bool):
    if use_schema_preprocessor:
        schema = load_feature_schema()
        return SchemaAwarePreprocessor(
            categorical_unknown_codes=schema.get("categorical_columns", {}),
            min_category_freq=10,
            max_missing_rate=0.98,
        )
    return TabularPreprocessor()


class SmoothCIndexModel:
    def __init__(
        self,
        l2: float = 2.0,
        scale: float = 1.0,
        max_iter: int = 80,
        tol: float = 1e-6,
        use_schema_preprocessor: bool = True,
    ) -> None:
        if l2 < 0.0:
            raise ValueError("l2 regularization must be non-negative")
        if scale <= 0.0:
            raise ValueError("scale must be strictly positive")
        self.l2 = float(l2)
        self.scale = float(scale)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.preprocessor_ = _make_smooth_preprocessor(self.use_schema_preprocessor)
        self.coef_: Optional[np.ndarray] = None
        self.converged_: bool = False
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "SmoothCIndexModel":
        times = np.asarray(event_times, dtype=np.float64)
        events = np.asarray(event_observed, dtype=np.int64)
        if times.ndim != 1 or events.ndim != 1 or len(times) != len(events):
            raise ValueError("event_times and event_observed must be 1D arrays of equal length")
        if not np.all(np.isfinite(times)) or np.any(times <= 0.0):
            raise ValueError("event_times must be finite and strictly positive")
        if not np.all((events == 0) | (events == 1)):
            raise ValueError("event_observed must contain only 0 or 1")
        if int(np.sum(events)) == 0:
            raise ValueError("at least one observed event is required")

        X_tr = self.preprocessor_.fit_transform(X)
        p = X_tr.shape[1]
        if p == 0:
            self.coef_ = np.zeros(0, dtype=np.float64)
            self.converged_ = True
            self.backend_ = "scipy_smooth_cindex_l2"
            return self

        ev_i = events[:, None] == 1
        valid = (ev_i & (times[:, None] < times[None, :])) | (
            ev_i & (events[None, :] == 1) & (times[:, None] == times[None, :])
        )
        np.fill_diagonal(valid, False)

        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=np.float64)
            if sw.ndim != 1 or len(sw) != len(times):
                raise ValueError("sample_weight must be a 1D array matching X length")
            if np.any(~np.isfinite(sw)) or np.any(sw < 0.0):
                raise ValueError("sample_weight must be finite and non-negative")
            mean_sw = float(np.mean(sw))
            sw_norm = sw / mean_sw if mean_sw > 0.0 else np.ones_like(sw)
            w_mat = valid.astype(np.float64) * (sw_norm[:, None] * sw_norm[None, :])
        else:
            w_mat = valid.astype(np.float64)

        total_w = float(np.sum(w_mat))
        if total_w <= 0.0:
            self.coef_ = np.zeros(p, dtype=np.float64)
            self.converged_ = True
            self.backend_ = "scipy_smooth_cindex_l2"
            return self

        scale = self.scale
        l2 = self.l2

        def _obj(beta: np.ndarray):
            f = X_tr @ beta
            diff = scale * (f[:, None] - f[None, :])
            loss_pairs = -float(np.sum(w_mat * log_expit(diff))) / total_w
            reg = 0.5 * l2 * float(np.dot(beta, beta))
            prob_wrong = expit(-diff) * w_mat
            g_f = scale * (np.sum(prob_wrong, axis=0) - np.sum(prob_wrong, axis=1)) / total_w
            grad = (X_tr.T @ g_f) + l2 * beta
            return loss_pairs + reg, grad

        res = minimize(
            fun=_obj,
            x0=np.zeros(p, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": self.tol, "gtol": max(self.tol * 10.0, 1e-6)},
        )
        self.coef_ = np.asarray(res.x, dtype=np.float64)
        self.converged_ = bool(res.success)
        self.backend_ = "scipy_smooth_cindex_l2"
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None or self.backend_ == "unfitted":
            raise RuntimeError("SmoothCIndexModel must be fitted before predict")
        X_arr = self.preprocessor_.transform(X)
        if self.coef_.size == 0 or X_arr.shape[1] == 0:
            return np.zeros(len(X), dtype=np.float64)
        preds = np.asarray(X_arr @ self.coef_, dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise ValueError("SmoothCIndexModel produced non-finite predictions")
        return preds
