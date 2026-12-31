from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.ensemble.blender import rank_average
from src.models.cox_ridge import CoxRidgeModel
from src.models.xgb_cox import XGBCoxModel


HARMONIZED_EXTERNAL_FEATURES = (
    "AGEGROUP",
    "MENOSTAT",
    "HISTGRAD",
    "STAGE_NUM",
    "ER_POS",
    "PR_POS",
    "HER2_POS",
    "PRIOR_THERAPY_ANY",
    "DISEASE_BURDEN",
)


def map_novartis_to_harmonized_schema(X: pd.DataFrame) -> pd.DataFrame:
    def _num(col: str) -> pd.Series:
        if col in X.columns:
            return pd.to_numeric(X[col], errors="coerce")
        return pd.Series(np.nan, index=X.index, dtype=np.float64)

    stage_bsl = _num("STAGEBSL")
    stage_init = _num("STAGEINIT")
    stage_num = stage_bsl.where(stage_bsl.notna(), stage_init)

    prior_any = (
        (_num("PRIORMED_COUNT").fillna(0.0) > 0.0)
        | (_num("PRIORRAD_COUNT").fillna(0.0) > 0.0)
    ).astype(np.float64)

    metaloc_sum = pd.Series(0.0, index=X.index, dtype=np.float64)
    for idx in range(1, 7):
        metaloc_sum = metaloc_sum + _num(f"METALOC{idx}").fillna(0.0)

    return pd.DataFrame(
        {
            "AGEGROUP": _num("AGEGROUP"),
            "MENOSTAT": _num("MENOSTAT"),
            "HISTGRAD": _num("HISTGRAD"),
            "STAGE_NUM": stage_num,
            "ER_POS": _num("RECSTATUS2"),
            "PR_POS": _num("RECSTATUS3"),
            "HER2_POS": _num("RECSTATUS1"),
            "PRIOR_THERAPY_ANY": prior_any,
            "DISEASE_BURDEN": metaloc_sum,
        },
        index=X.index,
    )


class ExternalPrognosticPrior:
    def __init__(self, l2: float = 5.0, random_state: int = 17) -> None:
        self.l2 = float(l2)
        self.random_state = int(random_state)
        self.rfs_cox_: Optional[CoxRidgeModel] = None
        self.rfs_gb_: Optional[XGBCoxModel] = None
        self.all_gb_: Optional[XGBCoxModel] = None
        self.n_total_patients_: int = 0
        self.n_pfs_patients_: int = 0
        self.n_rfs_patients_: int = 0
        self.fitted_: bool = False

    def fit_from_harmonized_table(
        self,
        ext_df: pd.DataFrame,
        competition_only: bool = True,
    ) -> "ExternalPrognosticPrior":
        df = ext_df.copy()
        if competition_only and "COMPETITION_ALLOWED" in df.columns:
            df = df.loc[df["COMPETITION_ALLOWED"].astype(bool)].copy()

        feat_cols = [c for c in HARMONIZED_EXTERNAL_FEATURES if c in df.columns]
        if len(feat_cols) < 4 or df.empty:
            self.fitted_ = False
            return self

        valid_mask = (
            pd.to_numeric(df["TIME_DAYS"], errors="coerce").notna()
            & (pd.to_numeric(df["TIME_DAYS"], errors="coerce") > 1.0)
            & pd.to_numeric(df["EVENT"], errors="coerce").isin([0, 1])
        )
        df = df.loc[valid_mask].copy()
        if len(df) < 40 or int(df["EVENT"].sum()) < 10:
            self.fitted_ = False
            return self

        self.n_total_patients_ = int(len(df))
        self.n_pfs_patients_ = int((df["ENDPOINT_TYPE"] == "PFS").sum())

        X_all = df.loc[:, feat_cols]
        t_all = df["TIME_DAYS"].to_numpy(dtype=np.float64)
        e_all = df["EVENT"].to_numpy(dtype=np.int64)
        self.all_gb_ = XGBCoxModel(
            n_estimators=60,
            learning_rate=0.04,
            max_depth=2,
            min_samples_leaf=40,
            subsample=0.8,
            l2_leaf=3.0,
            random_state=self.random_state,
            use_schema_preprocessor=False,
        ).fit(X_all, t_all, e_all)

        rfs_sub = df.loc[df["ENDPOINT_TYPE"].isin(["RFS", "DFS"])].copy()
        if len(rfs_sub) >= 40 and int(rfs_sub["EVENT"].sum()) >= 10:
            X_rfs = rfs_sub.loc[:, feat_cols]
            t_rfs = rfs_sub["TIME_DAYS"].to_numpy(dtype=np.float64)
            e_rfs = rfs_sub["EVENT"].to_numpy(dtype=np.int64)
            self.rfs_cox_ = CoxRidgeModel(l2=self.l2, use_schema_preprocessor=False).fit(X_rfs, t_rfs, e_rfs)
            self.rfs_gb_ = XGBCoxModel(
                n_estimators=60,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=40,
                subsample=0.8,
                l2_leaf=3.0,
                random_state=self.random_state,
                use_schema_preprocessor=False,
            ).fit(X_rfs, t_rfs, e_rfs)
            self.n_rfs_patients_ = int(len(rfs_sub))

        self.fitted_ = (self.all_gb_ is not None) or (self.rfs_cox_ is not None)
        return self

    def transform_novartis(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        if not self.fitted_:
            return out
        harm = map_novartis_to_harmonized_schema(X)
        if self.rfs_cox_ is not None and self.rfs_gb_ is not None:
            out["fe_ext_rfs_prior"] = rank_average(
                [self.rfs_cox_.predict(harm), self.rfs_gb_.predict(harm)]
            )
        elif self.rfs_cox_ is not None:
            out["fe_ext_rfs_prior"] = self.rfs_cox_.predict(harm)
        if self.all_gb_ is not None:
            out["fe_ext_multi_cohort_prior"] = self.all_gb_.predict(harm)
        return out

    def summary(self) -> Dict[str, Any]:
        return {
            "fitted": self.fitted_,
            "n_total_patients": self.n_total_patients_,
            "n_pfs_patients": self.n_pfs_patients_,
            "n_rfs_patients": self.n_rfs_patients_,
        }
