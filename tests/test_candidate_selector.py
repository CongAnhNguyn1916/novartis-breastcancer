import pytest

from kaggle_manager.candidate_selector import Candidate, select_candidates


def test_selects_three_unique_roles():
    candidates = [
        Candidate(
            experiment_id="exp_cv",
            model_name="lgb",
            cv_mean=0.720,
            cv_std=0.045,
            domain_shift_score=0.61,
            public_lb=0.65,
            runtime_hours=2.0,
        ),
        Candidate(
            experiment_id="exp_robust",
            model_name="ridge",
            cv_mean=0.712,
            cv_std=0.008,
            domain_shift_score=0.70,
            public_lb=0.66,
            runtime_hours=0.5,
        ),
        Candidate(
            experiment_id="exp_ens",
            model_name="blend_v1",
            cv_mean=0.718,
            cv_std=0.012,
            domain_shift_score=0.69,
            public_lb=0.67,
            is_ensemble=True,
            runtime_hours=3.0,
        ),
        Candidate(
            experiment_id="exp_lb_overfit",
            model_name="overfit",
            cv_mean=0.650,
            cv_std=0.060,
            domain_shift_score=0.55,
            public_lb=0.95,
            runtime_hours=1.0,
        ),
    ]

    selected = select_candidates(candidates, max_candidates=3)
    assert len(selected) == 3
    assert [s.role for s in selected] == ["best_cv", "most_robust", "principled_ensemble"]
    ids = [s.candidate.experiment_id for s in selected]
    assert len(set(ids)) == 3
    assert ids[0] == "exp_cv"
    assert ids[1] == "exp_robust"
    assert ids[2] == "exp_ens"
    assert "exp_lb_overfit" not in ids


def test_respects_max_candidates_limit():
    candidates = [
        Candidate("e1", "m1", 0.72, 0.03),
        Candidate("e2", "m2", 0.71, 0.005),
        Candidate("e3", "m3", 0.715, 0.01, is_ensemble=True),
    ]
    selected = select_candidates(candidates, max_candidates=2)
    assert len(selected) == 2
    assert [s.role for s in selected] == ["best_cv", "most_robust"]


def test_rejects_public_lb_only_optimization():
    candidates = [Candidate("e1", "m1", 0.70, 0.02, public_lb=0.80)]
    with pytest.raises(ValueError):
        select_candidates(candidates, optimize_public_only=True)


def test_filters_out_runtime_exceeded_and_nan():
    candidates = [
        Candidate("too_slow", "m1", 0.90, 0.01, runtime_hours=10.5),
        Candidate("nan_cv", "m2", float("nan"), 0.01, runtime_hours=1.0),
        Candidate("valid", "m3", 0.70, 0.01, runtime_hours=3.0),
    ]
    selected = select_candidates(candidates, max_candidates=3, max_runtime_hours=9.0)
    assert len(selected) == 1
    assert selected[0].candidate.experiment_id == "valid"


def test_verified_runtime_and_stress_metadata():
    unverified = Candidate(
        experiment_id="unver",
        model_name="m1",
        cv_mean=0.635,
        cv_std=0.02,
        runtime_hours=None,
        verified_runtime=False,
        trial_eval=None,
        stress_profile={"worst_drop": 0.03},
    )
    verified_robust = Candidate(
        experiment_id="ver_rob",
        model_name="rsf",
        cv_mean=0.625,
        cv_std=0.015,
        runtime_hours=0.2,
        verified_runtime=True,
        trial_eval=None,
        stress_profile={"worst_drop": 0.02},
    )
    sel_all = select_candidates([unverified, verified_robust], max_candidates=2)
    status_by_id = {s.candidate.experiment_id: s.verification_status for s in sel_all}
    assert status_by_id["unver"] == "needs_verification"
    assert status_by_id["ver_rob"] == "verified"
    assert sel_all[0].candidate.trial_eval is None

    sel_only_ver = select_candidates(
        [unverified, verified_robust],
        max_candidates=2,
        require_verified_runtime=True,
    )
    assert [s.candidate.experiment_id for s in sel_only_ver] == ["ver_rob"]
