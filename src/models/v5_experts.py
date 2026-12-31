from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.ensemble.blender import rank_average, rank_average_by_domain
from src.features.clinical_views import (
    build_compact_view,
    build_plus_oncology_view,
    extract_v1_full_view,
)
from src.models.catboost_cox import CatBoostSurvivalModel
from src.models.domain_shift import (
    compute_trial_importance_weights,
    screen_shifted_trial_columns,
)
from src.models.external_transfer import ExternalPrognosticPrior
from src.models.lgbm_cox import LGBMCoxModel
from src.models.registry import RegistryExpertModel
from src.models.smooth_cindex import SmoothCIndexModel
from src.models.trial import RobustExpertModel
from src.models.xgb_aft import XGBAFTModel
from src.models.xgb_cox import XGBCoxModel


class V5PlusBackboneExpert:
    def __init__(
        self,
        weights: Tuple[float, float, float, float] = (0.35, 0.30, 0.15, 0.20),
        random_state: int = 17,
        use_schema_preprocessor: bool = True,
    ) -> None:
        self.weights = tuple(float(w) for w in weights)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.models_: List[Any] = []
        self.backends_: Dict[str, str] = {}
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "V5PlusBackboneExpert":
        m_xgb = XGBCoxModel(
            n_estimators=85,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=20,
            subsample=0.8,
            l2_leaf=2.0,
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(X, event_times, event_observed, sample_weight=sample_weight)

        m_lgb = LGBMCoxModel(
            n_estimators=90,
            learning_rate=0.05,
            max_depth=2,
            num_leaves=4,
            min_samples_leaf=20,
            subsample=0.8,
            colsample_bytree=0.75,
            l2_leaf=2.5,
            random_state=self.random_state + 12,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(X, event_times, event_observed, sample_weight=sample_weight)

        m_cb = CatBoostSurvivalModel(
            n_estimators=120,
            learning_rate=0.04,
            depth=3,
            l2_leaf_reg=5.0,
            random_state=self.random_state + 20,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(X, event_times, event_observed, sample_weight=sample_weight)

        m_aft = XGBAFTModel(
            l2=1.0,
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(X, event_times, event_observed)

        self.models_ = [m_xgb, m_lgb, m_cb, m_aft]
        self.backends_ = {
            "xgb_cox": m_xgb.backend_,
            "lgbm_cox": m_lgb.backend_,
            "catboost_cox": m_cb.backend_,
            "xgb_aft": m_aft.backend_,
        }
        parts = ",".join(f"{k}={v}" for k, v in self.backends_.items())
        self.backend_ = f"plus_backbone({parts})"
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("V5PlusBackboneExpert must be fitted before predict")
        preds = [m.predict(X) for m in self.models_]
        return rank_average(preds, weights=self.weights)

    def predict_by_domain(self, X: pd.DataFrame, domains: Sequence) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("V5PlusBackboneExpert must be fitted before predict")
        preds = [m.predict(X) for m in self.models_]
        return rank_average_by_domain(preds, domains=domains, weights=self.weights)


def _attach_external_meta(
    view_df: pd.DataFrame,
    raw_X: pd.DataFrame,
    external_prior: Optional[ExternalPrognosticPrior],
) -> pd.DataFrame:
    if external_prior is None or not getattr(external_prior, "fitted_", False):
        return view_df
    meta = external_prior.transform_novartis(raw_X)
    if meta.empty:
        return view_df
    return pd.concat([view_df, meta], axis=1)


class V5RegistryExpertModel:
    def __init__(
        self,
        weights: Tuple[float, float, float, float] = (0.28, 0.24, 0.28, 0.20),
        random_state: int = 17,
        use_schema_preprocessor: bool = True,
        external_prior: Optional[ExternalPrognosticPrior] = None,
    ) -> None:
        self.weights = tuple(float(w) for w in weights)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.external_prior = external_prior
        self.v1_expert_: Optional[RegistryExpertModel] = None
        self.compact_expert_: Optional[RegistryExpertModel] = None
        self.plus_expert_: Optional[V5PlusBackboneExpert] = None
        self.smooth_c_expert_: Optional[SmoothCIndexModel] = None
        self.v1_cols_: List[str] = []
        self.backends_: Dict[str, str] = {}
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
    ) -> "V5RegistryExpertModel":
        v1_view = extract_v1_full_view(X)
        self.v1_cols_ = list(v1_view.columns)
        compact_view = _attach_external_meta(build_compact_view(X), X, self.external_prior)
        plus_view = _attach_external_meta(build_plus_oncology_view(X), X, self.external_prior)

        self.v1_expert_ = RegistryExpertModel(
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(v1_view, event_times, event_observed)

        self.compact_expert_ = RegistryExpertModel(
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(compact_view, event_times, event_observed)

        self.plus_expert_ = V5PlusBackboneExpert(
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(plus_view, event_times, event_observed)

        self.smooth_c_expert_ = SmoothCIndexModel(
            l2=2.0,
            scale=1.0,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(plus_view, event_times, event_observed)

        self.backends_ = {
            "v1_full": self.v1_expert_.backend_,
            "compact": self.compact_expert_.backend_,
            "plus": self.plus_expert_.backend_,
            "smooth_c": self.smooth_c_expert_.backend_,
        }
        self.backend_ = (
            f"v5_registry(plus={self.plus_expert_.backend_},"
            f"smooth_c={self.smooth_c_expert_.backend_})"
        )
        return self

    def _branch_predictions(self, X: pd.DataFrame) -> List[np.ndarray]:
        if (
            self.v1_expert_ is None
            or self.compact_expert_ is None
            or self.plus_expert_ is None
            or self.smooth_c_expert_ is None
        ):
            raise RuntimeError("V5RegistryExpertModel must be fitted before predict")
        v1_view = X.reindex(columns=self.v1_cols_)
        compact_view = _attach_external_meta(build_compact_view(X), X, self.external_prior)
        plus_view = _attach_external_meta(build_plus_oncology_view(X), X, self.external_prior)
        return [
            self.v1_expert_.predict(v1_view),
            self.compact_expert_.predict(compact_view),
            self.plus_expert_.predict(plus_view),
            self.smooth_c_expert_.predict(plus_view),
        ]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return rank_average(self._branch_predictions(X), weights=self.weights)

    def predict_by_domain(self, X: pd.DataFrame, domains: Sequence) -> np.ndarray:
        return rank_average_by_domain(
            self._branch_predictions(X),
            domains=domains,
            weights=self.weights,
        )


class V5TrialExpertModel:
    def __init__(
        self,
        weights: Tuple[float, float, float, float] = (0.30, 0.30, 0.20, 0.20),
        random_state: int = 17,
        use_schema_preprocessor: bool = True,
        min_trial_rows_for_adaptation: int = 30,
        external_prior: Optional[ExternalPrognosticPrior] = None,
    ) -> None:
        self.weights = tuple(float(w) for w in weights)
        self.random_state = int(random_state)
        self.use_schema_preprocessor = bool(use_schema_preprocessor)
        self.min_trial_rows_for_adaptation = int(min_trial_rows_for_adaptation)
        self.external_prior = external_prior
        self.plus_expert_: Optional[V5PlusBackboneExpert] = None
        self.compact_expert_: Optional[RegistryExpertModel] = None
        self.smooth_c_expert_: Optional[SmoothCIndexModel] = None
        self.robust_expert_: Optional[RobustExpertModel] = None
        self.kept_plus_cols_: List[str] = []
        self.dropped_shift_cols_: List[str] = []
        self.screen_report_: Dict[str, Any] = {}
        self.shift_diagnostics_: Dict[str, Any] = {}
        self.backends_: Dict[str, str] = {}
        self.backend_: str = "unfitted"

    def fit(
        self,
        X: pd.DataFrame,
        event_times,
        event_observed,
        X_target_domain: Optional[pd.DataFrame] = None,
    ) -> "V5TrialExpertModel":
        compact_view = _attach_external_meta(build_compact_view(X), X, self.external_prior)
        plus_view = _attach_external_meta(build_plus_oncology_view(X), X, self.external_prior)
        compact_target = (
            _attach_external_meta(build_compact_view(X_target_domain), X_target_domain, self.external_prior)
            if X_target_domain is not None and len(X_target_domain) > 0
            else None
        )
        plus_target = (
            _attach_external_meta(build_plus_oncology_view(X_target_domain), X_target_domain, self.external_prior)
            if X_target_domain is not None and len(X_target_domain) > 0
            else None
        )

        kept_cols, dropped_cols, screen_rep = screen_shifted_trial_columns(
            plus_view,
            plus_target,
            min_trial_rows=self.min_trial_rows_for_adaptation,
        )
        self.kept_plus_cols_ = kept_cols
        self.dropped_shift_cols_ = dropped_cols
        self.screen_report_ = screen_rep

        imp_weights, shift_diag = compute_trial_importance_weights(
            compact_view,
            compact_target,
            min_trial_rows=self.min_trial_rows_for_adaptation,
            random_state=self.random_state,
        )
        self.shift_diagnostics_ = shift_diag
        sw_opt = imp_weights if shift_diag.get("active", False) else None

        plus_filtered = plus_view.loc[:, self.kept_plus_cols_]

        self.plus_expert_ = V5PlusBackboneExpert(
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(plus_filtered, event_times, event_observed, sample_weight=sw_opt)

        self.compact_expert_ = RegistryExpertModel(
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(compact_view, event_times, event_observed)

        self.smooth_c_expert_ = SmoothCIndexModel(
            l2=2.5,
            scale=1.0,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(plus_filtered, event_times, event_observed, sample_weight=sw_opt)

        self.robust_expert_ = RobustExpertModel(
            random_state=self.random_state,
            use_schema_preprocessor=self.use_schema_preprocessor,
        ).fit(plus_filtered, event_times, event_observed)

        self.backends_ = {
            "plus": self.plus_expert_.backend_,
            "compact": self.compact_expert_.backend_,
            "smooth_c": self.smooth_c_expert_.backend_,
            "robust": self.robust_expert_.backend_,
        }
        adapt_tag = "transductive_iw" if shift_diag.get("active", False) else "static_invariant"
        self.backend_ = (
            f"v5_trial[{adapt_tag}](plus={self.plus_expert_.backend_},"
            f"smooth_c={self.smooth_c_expert_.backend_},"
            f"robust={self.robust_expert_.backend_})"
        )
        return self

    def _branch_predictions(self, X: pd.DataFrame) -> List[np.ndarray]:
        if (
            self.plus_expert_ is None
            or self.compact_expert_ is None
            or self.smooth_c_expert_ is None
            or self.robust_expert_ is None
        ):
            raise RuntimeError("V5TrialExpertModel must be fitted before predict")
        compact_view = _attach_external_meta(build_compact_view(X), X, self.external_prior)
        plus_filtered = _attach_external_meta(build_plus_oncology_view(X), X, self.external_prior).reindex(
            columns=self.kept_plus_cols_
        )
        return [
            self.plus_expert_.predict(plus_filtered),
            self.compact_expert_.predict(compact_view),
            self.smooth_c_expert_.predict(plus_filtered),
            self.robust_expert_.predict(plus_filtered),
        ]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return rank_average(self._branch_predictions(X), weights=self.weights)

    def predict_by_domain(self, X: pd.DataFrame, domains: Sequence) -> np.ndarray:
        return rank_average_by_domain(
            self._branch_predictions(X),
            domains=domains,
            weights=self.weights,
        )
