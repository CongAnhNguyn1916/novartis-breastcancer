import sys
import types

import numpy as np
import pandas as pd

from src.data.cbioportal import harmonize_cbioportal_study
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
from src.models.router import DomainRouter
from src.models.smooth_cindex import SmoothCIndexModel
from src.models.v5_experts import V5RegistryExpertModel, V5TrialExpertModel
from src.validation.metrics import harrell_c_index


def _synthetic_clinical_frame(n: int = 90, seed: int = 17) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    age = rng.choice([1, 2, 3, 4], size=n)
    metaloc4 = rng.integers(0, 2, size=n)
    stageinitday = -rng.uniform(20.0, 2500.0, size=n)
    ecog_max = rng.choice([0.0, 1.0, 2.0], size=n)
    priormed_last = -rng.uniform(10.0, 600.0, size=n)

    lin = 0.7 * metaloc4 + 0.5 * ecog_max + 0.001 * priormed_last - 0.15 * age
    u = np.clip(rng.uniform(size=n), 1e-6, 1.0 - 1e-6)
    ev_t = -np.log(u) / np.exp(lin) * 260.0 + 105.0
    cens_t = rng.uniform(150.0, 650.0, size=n)
    times = np.minimum(ev_t, cens_t)
    events = (ev_t <= cens_t).astype(int)

    df = pd.DataFrame(
        {
            "MENOSTAT": rng.choice([1.0, 2.0], size=n),
            "AGEGROUP": age,
            "STAGEINIT": rng.choice([2.0, 3.0, 8.0], size=n),
            "STAGEINITDAY": stageinitday,
            "STAGEBSL": 8.0,
            "META": 1.0,
            "LOC": rng.integers(0, 2, size=n),
            "METALOC1": rng.integers(0, 2, size=n),
            "METALOC2": rng.integers(0, 2, size=n),
            "METALOC3": rng.integers(0, 2, size=n),
            "METALOC4": metaloc4,
            "METALOC5": 0.0,
            "METALOC6": 0.0,
            "RECSTATUS1": 0.0,
            "RECSTATUS2": 1.0,
            "RECSTATUS3": 1.0,
            "HISTGRAD": rng.choice([1.0, 2.0, 3.0], size=n),
            "THERAPY1": 0.0,
            "THERAPY2": 1.0,
            "THERAPY3": 0.0,
            "THERAPY4": 0.0,
            "THERAPY5": rng.integers(0, 2, size=n),
            "ECOG_ECOG_first": 0.0,
            "ECOG_ECOG_last": ecog_max,
            "ECOG_ECOG_max": ecog_max,
            "ECOG_ECOG_delta": ecog_max,
            "PRIORMED_COUNT": rng.integers(0, 4, size=n),
            "PRIORMED_DAYS_TO_LANDMARK": 99.0 - priormed_last,
            "PRIORMED_LAST_START_DAY": priormed_last - 90.0,
            "PRIORMED_LAST_END_DAY": priormed_last,
            "PRIORMED_DUR_SUM": 90.0,
            "PRIORRAD_COUNT": rng.integers(0, 2, size=n),
            "PRIORSUR_COUNT": 1.0,
            "PRIORSUR_DAYS_TO_LANDMARK": 400.0,
            "CMCOUNT": rng.integers(0, 5, size=n),
            "CMATC_1": rng.integers(0, 2, size=n),
            "SAECOUNT": rng.integers(0, 3, size=n),
            "SAESOC_1": rng.integers(0, 2, size=n),
            "CTCCOUNT": rng.integers(0, 3, size=n),
            "AEACNRIB": rng.choice([np.nan, 1.0, 2.0], size=n),
            "VS_PULSE_PRESSURE_mean": rng.normal(50.0, 10.0, size=n),
            "ECG_QTCFTIME_max": rng.normal(420.0, 20.0, size=n),
        }
    )
    return df, times, events


def test_v5_clinical_views_exclude_shifted_cmatc_and_sae_codes():
    X, _, _ = _synthetic_clinical_frame(40)
    v1 = extract_v1_full_view(X)
    assert "SAECOUNT" not in v1.columns
    assert "SAESOC_1" not in v1.columns
    assert "VS_PULSE_PRESSURE_mean" not in v1.columns
    assert "CMATC_1" in v1.columns

    comp = build_compact_view(X)
    plus = build_plus_oncology_view(X)
    for view in (comp, plus):
        assert "CMATC_1" not in view.columns
        assert "SAESOC_1" not in view.columns
        assert "fe_dfi_log" in view.columns
        assert "fe_n_metaloc" in view.columns
    assert "fe_therapy_total" in plus.columns
    assert "SAECOUNT" in plus.columns
    assert "VS_PULSE_PRESSURE_mean" in plus.columns


def test_smooth_cindex_and_lgbm_catboost_fallbacks_and_mocks(monkeypatch):
    X, t, e = _synthetic_clinical_frame(70)
    plus = build_plus_oncology_view(X)
    weights = np.linspace(0.6, 1.4, len(plus))

    sm = SmoothCIndexModel(l2=2.0, scale=1.0, use_schema_preprocessor=False)
    sm.fit(plus, t, e, sample_weight=weights)
    assert sm.backend_ == "scipy_smooth_cindex_l2"
    p_sm = sm.predict(plus)
    assert p_sm.shape == (len(plus),)
    assert harrell_c_index(t, e, p_sm) > 0.55

    lgb_fb = LGBMCoxModel(n_estimators=25, use_schema_preprocessor=False).fit(plus, t, e, sample_weight=weights)
    assert lgb_fb.backend_ in ("lightgbm_breslow_cox", "sklearn_gb_cox_colsample_fallback")
    assert np.all(np.isfinite(lgb_fb.predict(plus)))

    cb_fb = CatBoostSurvivalModel(n_estimators=30, use_schema_preprocessor=False).fit(plus, t, e, sample_weight=weights)
    assert cb_fb.backend_ in ("catboost_cox", "scipy_smooth_cindex_fallback")
    assert np.all(np.isfinite(cb_fb.predict(plus)))

    class _FakeLGBMRegressor:
        def __init__(self, **kwargs):
            self.objective = kwargs["objective"]

        def fit(self, X_arr, y_dummy):
            g, h = self.objective(y_dummy, np.zeros(len(y_dummy)))
            assert len(g) == len(y_dummy) and len(h) == len(y_dummy)
            return self

        def predict(self, X_arr, raw_score=False):
            assert raw_score is True
            return np.linspace(-0.5, 0.5, len(X_arr))

    fake_lgb = types.ModuleType("lightgbm")
    fake_lgb.LGBMRegressor = _FakeLGBMRegressor
    monkeypatch.setitem(sys.modules, "lightgbm", fake_lgb)
    lgb_m = LGBMCoxModel(n_estimators=10, use_schema_preprocessor=False).fit(plus, t, e)
    assert lgb_m.backend_ == "lightgbm_breslow_cox"
    assert lgb_m.predict(plus).shape == (len(plus),)

    class _FakeCatBoostRegressor:
        def __init__(self, **kwargs):
            assert kwargs["loss_function"] == "Cox"
            assert kwargs["allow_writing_files"] is False

        def fit(self, X_arr, signed_y, sample_weight=None):
            assert len(signed_y) == len(X_arr)
            return self

        def predict(self, X_arr):
            return np.linspace(0.1, 0.9, len(X_arr))

    fake_cb = types.ModuleType("catboost")
    fake_cb.CatBoostRegressor = _FakeCatBoostRegressor
    monkeypatch.setitem(sys.modules, "catboost", fake_cb)
    cb_m = CatBoostSurvivalModel(n_estimators=10, use_schema_preprocessor=False).fit(plus, t, e)
    assert cb_m.backend_ == "catboost_cox"
    assert cb_m.predict(plus).shape == (len(plus),)


def test_transductive_domain_shift_screening_and_v5_experts():
    X_tr, t_tr, e_tr = _synthetic_clinical_frame(80, seed=17)
    X_te_trial, _, _ = _synthetic_clinical_frame(50, seed=43)
    X_te_trial["ECG_QTCFTIME_max"] = np.nan
    X_te_trial["AGEGROUP"] = 1

    plus_tr = build_plus_oncology_view(X_tr)
    plus_te = build_plus_oncology_view(X_te_trial)
    kept, dropped, rep = screen_shifted_trial_columns(plus_tr, plus_te, min_trial_rows=30)
    assert rep["screened"] is True
    assert "ECG_QTCFTIME_max" in dropped
    assert "AGEGROUP" in kept

    comp_tr = build_compact_view(X_tr)
    comp_te = build_compact_view(X_te_trial)
    w, w_diag = compute_trial_importance_weights(comp_tr, comp_te, min_trial_rows=30)
    assert w_diag["active"] is True
    assert np.isclose(np.mean(w), 1.0, atol=1e-5)
    assert np.all((w >= 0.3) & (w <= 3.5))

    reg_exp = V5RegistryExpertModel(random_state=17).fit(X_tr, t_tr, e_tr)
    tri_exp = V5TrialExpertModel(random_state=17, min_trial_rows_for_adaptation=30).fit(
        X_tr, t_tr, e_tr, X_target_domain=X_te_trial
    )
    assert "ECG_QTCFTIME_max" in tri_exp.dropped_shift_cols_
    assert tri_exp.shift_diagnostics_["active"] is True

    X_test_mix = pd.concat([X_te_trial.iloc[:15], X_tr.iloc[:15]], ignore_index=True)
    domains = np.array([1] * 15 + [2] * 15)
    router = DomainRouter(registry_expert=reg_exp, trial_expert=tri_exp, mode="routed")
    preds = router.predict(X_test_mix, domains=domains)
    assert preds.shape == (30,)
    assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_cbioportal_harmonizer_and_external_prognostic_transfer():
    rng = np.random.default_rng(17)
    n_ext = 60
    pat_df = pd.DataFrame(
        {
            "patientId": [f"P_{i:03d}" for i in range(n_ext)],
            "CANCER_TYPE": "Breast Cancer",
            "RFS_MONTHS": rng.uniform(4.0, 80.0, size=n_ext),
            "RFS_STATUS": rng.choice(["0:Not Recurred", "1:Recurred"], size=n_ext),
            "AGE_AT_DIAGNOSIS": rng.uniform(35.0, 78.0, size=n_ext),
            "INFERRED_MENOPAUSAL_STATE": rng.choice(["Pre", "Post"], size=n_ext),
            "GRADE": rng.choice(["1", "2", "3"], size=n_ext),
            "TUMOR_STAGE": rng.choice(["2", "3", "4"], size=n_ext),
            "ER_STATUS": rng.choice(["Positive", "Negative"], size=n_ext),
            "PR_STATUS": rng.choice(["Positive", "Negative"], size=n_ext),
            "HER2_STATUS": rng.choice(["Positive", "Negative"], size=n_ext),
            "HORMONE_THERAPY": rng.choice(["YES", "NO"], size=n_ext),
        }
    )
    harm = harmonize_cbioportal_study("brca_metabric", pat_df)
    assert len(harm) == n_ext
    assert set(harm["ENDPOINT_TYPE"].unique()) == {"RFS"}

    prior = ExternalPrognosticPrior(l2=2.0).fit_from_harmonized_table(harm)
    assert prior.fitted_ is True

    X_nov, t_nov, e_nov = _synthetic_clinical_frame(50, seed=23)
    meta = prior.transform_novartis(X_nov)
    assert "fe_ext_rfs_prior" in meta.columns
    assert "fe_ext_multi_cohort_prior" in meta.columns

    reg_ext = V5RegistryExpertModel(random_state=17, external_prior=prior).fit(X_nov, t_nov, e_nov)
    tri_ext = V5TrialExpertModel(random_state=17, external_prior=prior).fit(X_nov, t_nov, e_nov)
    assert np.all(np.isfinite(reg_ext.predict(X_nov)))
    assert np.all(np.isfinite(tri_ext.predict(X_nov)))
