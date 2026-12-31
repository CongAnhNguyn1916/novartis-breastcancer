from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from src.features.pipeline import TabularPreprocessor
from src.features.schema import SchemaAwarePreprocessor, load_feature_schema
from src.validation.metrics import harrell_c_index


def encode_cox_signed_target(event_times, event_observed) -> np.ndarray:
    times = np.asarray(event_times, dtype=np.float64)
    events = np.asarray(event_observed, dtype=np.float64)
    if times.ndim != 1 or events.ndim != 1 or len(times) != len(events):
        raise ValueError("event_times and event_observed must be 1D arrays of equal length")
    if not np.all(np.isfinite(times)) or np.any(times <= 0.0):
        raise ValueError("event_times must be finite and strictly positive")
    if not np.all((events == 0.0) | (events == 1.0)):
        raise ValueError("event_observed must contain only 0 or 1")
    return np.where(events == 1.0, times, -times)


def _breslow_grad_hess(
    f: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    if sample_weight is not None:
        sw = np.asarray(sample_weight, dtype=np.float64)
        if sw.ndim != 1 or len(sw) != len(times):
            raise ValueError("sample_weight must be a 1D array matching times length")
        if np.any(~np.isfinite(sw)) or np.any(sw < 0.0):
            raise ValueError("sample_weight must be finite and non-negative")
        mean_sw = float(np.mean(sw))
        sw_norm = sw / mean_sw if mean_sw > 0.0 else np.ones_like(sw)
    else:
        sw_norm = np.ones(len(times), dtype=np.float64)

    n_events = float(np.sum(sw_norm * events))
    if n_events <= 0.0:
        raise ValueError("at least one observed event is required")

    order = np.argsort(-times, kind="mergesort")
    t_sorted = times[order]
    e_sorted = events[order]
    f_sorted = f[order]
    sw_sorted = sw_norm[order]

    f_max = float(np.max(f_sorted))
    f_shifted = np.clip(f_sorted - f_max, -500.0, 0.0)
    w = np.exp(f_shifted)
    sw_w = sw_sorted * w
    sw_e = sw_sorted * e_sorted

    _, group_idx = np.unique(-t_sorted, return_inverse=True)
    n_groups = int(group_idx[-1]) + 1

    r_g = np.bincount(group_idx, weights=sw_w, minlength=n_groups)
    d_g = np.bincount(group_idx, weights=sw_e, minlength=n_groups)
    s_g = np.cumsum(r_g)
    ev_mask = d_g > 0.0

    safe_s = np.maximum(s_g[ev_mask], 1e-300)
    log_s_term = float(np.sum(d_g[ev_mask] * np.log(safe_s)))
    lin_term = float(np.sum(sw_e * f_shifted))
    loss = (log_s_term - lin_term) / n_events

    h_inc = np.zeros(n_groups, dtype=np.float64)
    h2_inc = np.zeros(n_groups, dtype=np.float64)
    h_inc[ev_mask] = d_g[ev_mask] / safe_s
    h2_inc[ev_mask] = d_g[ev_mask] / (safe_s * safe_s)

    h_cum = np.cumsum(h_inc[::-1])[::-1]
    h2_cum = np.cumsum(h2_inc[::-1])[::-1]

    grad_sorted = (sw_w * h_cum[group_idx] - sw_e) / n_events
    hess_sorted = (sw_w * h_cum[group_idx] - (sw_w * sw_w) * h2_cum[group_idx]) / n_events
    hess_sorted = np.maximum(hess_sorted, 1e-8)

    grad = np.empty_like(grad_sorted)
    hess = np.empty_like(hess_sorted)
    grad[order] = grad_sorted
    hess[order] = hess_sorted
    return float(loss), grad, hess


def _make_preprocessor(use_schema_preprocessor: bool):
    if use_schema_preprocessor:
        schema = load_feature_schema()
        return SchemaAwarePreprocessor(
            categorical_unknown_codes=schema.get("categorical_columns", {}),
            min_category_freq=10,
            max_missing_rate=0.98,
        )
    return TabularPreprocessor()


class GradientBoostedCoxModel:
    def __init__(
        self,
        n_estimators: int = 80,
        learning_rate: float = 0.05,
        max_depth: int = 2,
        min_samples_leaf: int = 20,
        subsample: float = 0.8,
        l2_leaf: float = 2.0,
        random_state: int = 17,
        use_schema_preprocessor: bool = True,
        early_stopping_rounds: Optional[int] = None,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.l2_leaf = float(l2_leaf)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.early_stopping_rounds = early_stopping_rounds

        self.preprocessor_ = _make_preprocessor(self.use_schema_preprocessor)
        self.trees_ = []
        self.leaf_updates_ = []
        self.best_n_estimators_: int = 0
        self.backend_: str = "sklearn_gb_cox_fallback"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
        val_data: Optional[Tuple[pd.DataFrame, np.ndarray, np.ndarray]] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "GradientBoostedCoxModel":
        _ = encode_cox_signed_target(event_times, event_observed)
        times = np.asarray(event_times, dtype=np.float64)
        events = np.asarray(event_observed, dtype=np.float64)
        n_events = float(np.sum(events))
        if n_events <= 0.0:
            raise ValueError("at least one observed event is required")

        X_tr = self.preprocessor_.fit_transform(X)
        n_samples = X_tr.shape[0]
        if X_tr.shape[1] == 0:
            self.trees_ = []
            self.leaf_updates_ = []
            self.best_n_estimators_ = 0
            return self

        use_es = val_data is not None and self.early_stopping_rounds is not None
        if use_es:
            X_val_df, t_val, e_val = val_data
            X_val = self.preprocessor_.transform(X_val_df)
            t_val_arr = np.asarray(t_val, dtype=np.float64)
            e_val_arr = np.asarray(e_val, dtype=np.int64)
            f_val = np.zeros(X_val.shape[0], dtype=np.float64)
            best_score = -np.inf
            best_round = 0
            no_improve = 0

        rng = np.random.default_rng(self.random_state)
        f = np.zeros(n_samples, dtype=np.float64)
        self.trees_ = []
        self.leaf_updates_ = []
        n_sub = max(2, min(n_samples, int(round(n_samples * self.subsample))))
        reg_term = self.l2_leaf / max(n_events, 1.0)

        for step in range(self.n_estimators):
            _, grad, hess = _breslow_grad_hess(f, times, events, sample_weight=sample_weight)
            if n_sub < n_samples:
                idx = rng.choice(n_samples, size=n_sub, replace=False)
            else:
                idx = np.arange(n_samples)

            tree_seed = int(rng.integers(0, 2**31 - 1))
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=min(self.min_samples_leaf, max(1, n_sub // 2)),
                random_state=tree_seed,
            )
            tree.fit(X_tr[idx], -grad[idx])

            leaf_ids_all = tree.apply(X_tr)
            leaf_ids_sub = leaf_ids_all[idx]
            grad_sub = grad[idx]
            hess_sub = hess[idx]

            updates = {}
            for leaf_id in np.unique(leaf_ids_sub):
                mask = leaf_ids_sub == leaf_id
                denom = float(np.sum(hess_sub[mask])) + reg_term
                raw_step = -float(np.sum(grad_sub[mask])) / max(denom, 1e-8)
                updates[int(leaf_id)] = float(np.clip(raw_step, -2.0, 2.0))

            step_pred = np.array(
                [updates.get(int(lid), 0.0) for lid in leaf_ids_all],
                dtype=np.float64,
            )
            f += self.learning_rate * step_pred
            self.trees_.append(tree)
            self.leaf_updates_.append(updates)

            if use_es:
                val_lids = tree.apply(X_val)
                val_step = np.array(
                    [updates.get(int(lid), 0.0) for lid in val_lids],
                    dtype=np.float64,
                )
                f_val += self.learning_rate * val_step
                try:
                    val_c = harrell_c_index(t_val_arr, e_val_arr, f_val)
                except ValueError:
                    val_c = 0.5
                if val_c > best_score + 1e-6:
                    best_score = val_c
                    best_round = step + 1
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= int(self.early_stopping_rounds):
                        break

        if use_es and best_round > 0:
            self.trees_ = self.trees_[:best_round]
            self.leaf_updates_ = self.leaf_updates_[:best_round]
            self.best_n_estimators_ = best_round
        else:
            self.best_n_estimators_ = len(self.trees_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_arr = self.preprocessor_.transform(X)
        preds = np.zeros(len(X), dtype=np.float64)
        for tree, updates in zip(self.trees_, self.leaf_updates_):
            lids = tree.apply(X_arr)
            step = np.array([updates.get(int(lid), 0.0) for lid in lids], dtype=np.float64)
            preds += self.learning_rate * step
        if not np.all(np.isfinite(preds)):
            raise ValueError("GradientBoostedCoxModel produced non-finite predictions")
        return preds


class XGBCoxModel:
    def __init__(
        self,
        n_estimators: int = 80,
        learning_rate: float = 0.05,
        max_depth: int = 2,
        min_samples_leaf: int = 20,
        subsample: float = 0.8,
        l2_leaf: float = 2.0,
        random_state: int = 17,
        use_schema_preprocessor: bool = True,
        early_stopping_rounds: Optional[int] = None,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.l2_leaf = float(l2_leaf)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.early_stopping_rounds = early_stopping_rounds
        self._model = None
        self.preprocessor_ = None
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
        val_data: Optional[Tuple[pd.DataFrame, np.ndarray, np.ndarray]] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "XGBCoxModel":
        signed_y = encode_cox_signed_target(event_times, event_observed)
        sw_arr = None
        if sample_weight is not None:
            sw_arr = np.asarray(sample_weight, dtype=np.float64)
            if sw_arr.ndim != 1 or len(sw_arr) != len(signed_y):
                raise ValueError("sample_weight must be a 1D array matching X length")
            if np.any(~np.isfinite(sw_arr)) or np.any(sw_arr < 0.0):
                raise ValueError("sample_weight must be finite and non-negative")
        try:
            import xgboost as xgb

            self.preprocessor_ = _make_preprocessor(self.use_schema_preprocessor)
            X_tr = self.preprocessor_.fit_transform(X)
            if X_tr.shape[1] == 0:
                self._model = None
                self.backend_ = "xgboost"
                return self
            params = {
                "objective": "survival:cox",
                "n_estimators": self.n_estimators,
                "learning_rate": self.learning_rate,
                "max_depth": self.max_depth,
                "min_child_weight": self.min_samples_leaf,
                "subsample": self.subsample,
                "reg_lambda": self.l2_leaf,
                "random_state": self.random_state,
                "n_jobs": 2,
            }
            if val_data is not None and self.early_stopping_rounds is not None:
                params["early_stopping_rounds"] = int(self.early_stopping_rounds)
            model = xgb.XGBRegressor(**params)
            fit_kwargs = {"verbose": False}
            if sw_arr is not None:
                fit_kwargs["sample_weight"] = sw_arr
            if val_data is not None and self.early_stopping_rounds is not None:
                X_v = self.preprocessor_.transform(val_data[0])
                y_v = encode_cox_signed_target(val_data[1], val_data[2])
                fit_kwargs["eval_set"] = [(X_v, y_v)]
            model.fit(X_tr, signed_y, **fit_kwargs)
            self._model = model
            self.backend_ = "xgboost"
            return self
        except ImportError:
            fallback = GradientBoostedCoxModel(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                subsample=self.subsample,
                l2_leaf=self.l2_leaf,
                random_state=self.random_state,
                use_schema_preprocessor=self.use_schema_preprocessor,
                early_stopping_rounds=self.early_stopping_rounds,
            )
            fallback.fit(
                X,
                event_times,
                event_observed,
                val_data=val_data,
                sample_weight=sw_arr,
            )
            self._model = fallback
            self.backend_ = fallback.backend_
            return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.backend_ == "unfitted":
            raise RuntimeError("XGBCoxModel must be fitted before predict")
        if self.backend_ == "xgboost":
            if self._model is None:
                return np.zeros(len(X), dtype=np.float64)
            X_arr = self.preprocessor_.transform(X)
            preds = np.asarray(
                self._model.predict(X_arr, output_margin=True),
                dtype=np.float64,
            )
        else:
            if self._model is None:
                raise RuntimeError("XGBCoxModel must be fitted before predict")
            preds = np.asarray(self._model.predict(X), dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise ValueError("XGBCoxModel produced non-finite predictions")
        return preds
