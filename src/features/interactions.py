from typing import List, Tuple

import numpy as np
import pandas as pd


def build_clinical_interactions(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    created: List[str] = []

    def _num(col: str) -> np.ndarray:
        return pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64)

    if "MHCOUNT" in out.columns and "ECOG_ECOG_delta" in out.columns:
        out["INT_MH_X_ECOG_DELTA"] = _num("MHCOUNT") * _num("ECOG_ECOG_delta")
        created.append("INT_MH_X_ECOG_DELTA")

    if "MHCOUNT" in out.columns and "ECOG_worst" in out.columns:
        out["INT_MH_X_ECOG_WORST"] = _num("MHCOUNT") * _num("ECOG_worst")
        created.append("INT_MH_X_ECOG_WORST")

    if "PRIORMED_COUNT" in out.columns and "ECOG_ECOG_last" in out.columns:
        out["INT_PRIORMED_X_ECOG_LAST"] = _num("PRIORMED_COUNT") * _num("ECOG_ECOG_last")
        created.append("INT_PRIORMED_X_ECOG_LAST")

    prior_parts = [c for c in ("PRIORMED_COUNT", "PRIORRAD_COUNT", "PRIORSUR_COUNT") if c in out.columns]
    if prior_parts and "ECOG_worst" in out.columns:
        total_prior = np.zeros(len(out), dtype=np.float64)
        for col in prior_parts:
            vals = _num(col)
            total_prior += np.where(np.isfinite(vals), vals, 0.0)
        out["INT_PRIORTOTAL_X_ECOG_WORST"] = total_prior * _num("ECOG_worst")
        created.append("INT_PRIORTOTAL_X_ECOG_WORST")

    if "QS1_SCORE1_delta" in out.columns and "VS_WEIGHT_REL_CHANGE" in out.columns:
        out["INT_QS1_X_WEIGHT_REL"] = _num("QS1_SCORE1_delta") * _num("VS_WEIGHT_REL_CHANGE")
        created.append("INT_QS1_X_WEIGHT_REL")

    if "ENV_PM25_WEIGHTED_MEAN" in out.columns and "MHCOUNT" in out.columns:
        out["INT_ENV_PM25_X_MH"] = _num("ENV_PM25_WEIGHTED_MEAN") * _num("MHCOUNT")
        created.append("INT_ENV_PM25_X_MH")

    return out, created
