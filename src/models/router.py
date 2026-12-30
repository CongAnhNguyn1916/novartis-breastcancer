from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from src.ensemble.blender import rank_normalize_within_domain


class DomainRouter:
    def __init__(
        self,
        registry_expert: Any,
        trial_expert: Optional[Any] = None,
        mode: str = "routed",
        domain_col: str = "STUDYTYPE",
        registry_domain: int = 2,
        trial_domain: int = 1,
    ) -> None:
        if mode not in ("routed", "shared"):
            raise ValueError(f"unsupported router mode: {mode}")
        self.registry_expert = registry_expert
        self.trial_expert = trial_expert if trial_expert is not None else registry_expert
        self.mode = mode
        self.domain_col = domain_col
        self.registry_domain = int(registry_domain)
        self.trial_domain = int(trial_domain)

    def _validate_domains(self, domains: Sequence) -> np.ndarray:
        dom = np.asarray(domains)
        if dom.ndim != 1:
            raise ValueError("domains must be a 1D array")
        if dom.size == 0:
            raise ValueError("domains must not be empty")
        allowed = {self.registry_domain, self.trial_domain}
        normalized = np.empty(dom.size, dtype=np.int64)
        for i, val in enumerate(dom.tolist()):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                raise ValueError("domains must not contain null or NaN values")
            if isinstance(val, (bool, str)):
                raise ValueError(f"invalid domain value: {val}")
            fval = float(val)
            if not np.isfinite(fval) or not fval.is_integer() or int(fval) not in allowed:
                raise ValueError(f"unknown domain value: {val}; allowed={sorted(allowed)}")
            normalized[i] = int(fval)
        return normalized

    def _predict_expert(self, expert: Any, X_sub: pd.DataFrame, dom_sub: np.ndarray) -> np.ndarray:
        if hasattr(expert, "predict_by_domain"):
            preds = np.asarray(expert.predict_by_domain(X_sub, dom_sub), dtype=np.float64)
        else:
            preds = np.asarray(expert.predict(X_sub), dtype=np.float64)
        if preds.ndim != 1 or preds.shape[0] != len(X_sub):
            raise ValueError("expert predict returned invalid shape")
        if not np.all(np.isfinite(preds)):
            raise ValueError("expert predict returned non-finite values")
        return rank_normalize_within_domain(preds, dom_sub)

    def predict(
        self,
        X: pd.DataFrame,
        domains: Optional[Sequence] = None,
    ) -> np.ndarray:
        if domains is None:
            if self.domain_col not in X.columns:
                raise ValueError(f"domain column {self.domain_col} missing and domains not supplied")
            raw_domains = X[self.domain_col].to_numpy()
        else:
            raw_domains = np.asarray(domains)

        if len(X) != len(raw_domains):
            raise ValueError("X and domains must share length")

        dom = self._validate_domains(raw_domains)
        output = np.full(len(X), np.nan, dtype=np.float64)

        for d in (self.trial_domain, self.registry_domain):
            mask = dom == d
            if not np.any(mask):
                continue
            X_sub = X.iloc[np.flatnonzero(mask)]
            dom_sub = dom[mask]
            if self.mode == "shared" or d == self.registry_domain:
                expert = self.registry_expert
            else:
                expert = self.trial_expert
            output[mask] = self._predict_expert(expert, X_sub, dom_sub)

        if not np.all(np.isfinite(output)):
            raise ValueError("DomainRouter produced non-finite predictions")
        return output
