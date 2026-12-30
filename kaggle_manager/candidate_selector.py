from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class Candidate:
    experiment_id: str
    model_name: str
    cv_mean: float
    cv_std: float
    domain_shift_score: Optional[float] = None
    public_lb: Optional[float] = None
    is_ensemble: bool = False
    runtime_hours: Optional[float] = None
    submission_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    verified_runtime: Optional[bool] = None
    cv_registry: Optional[float] = None
    trial_eval: Optional[float] = None
    stress_profile: Dict[str, Any] = field(default_factory=dict)
    model_family: str = ""
    split_id: str = ""
    config_hash: str = ""
    evidence_level: str = "unverified"


@dataclass(frozen=True)
class SelectedCandidate:
    role: str
    candidate: Candidate
    composite_score: float
    rationale: str
    verification_status: str = "verified"


def _candidate_verification_status(candidate: Candidate) -> str:
    if candidate.runtime_hours is None or candidate.verified_runtime is False:
        return "needs_verification"
    return "verified"


def compute_stability_score(
    candidate: Candidate,
    std_penalty: float = 0.5,
    shift_weight: float = 0.3,
    drop_penalty: float = 0.5,
) -> float:
    base_cv = candidate.cv_registry if candidate.cv_registry is not None else candidate.cv_mean
    base = base_cv - std_penalty * candidate.cv_std
    worst_drop = candidate.stress_profile.get("worst_drop") if candidate.stress_profile else None
    if worst_drop is not None and math.isfinite(float(worst_drop)):
        base -= drop_penalty * max(0.0, float(worst_drop))
    if candidate.domain_shift_score is None:
        return base
    return (1.0 - shift_weight) * base + shift_weight * candidate.domain_shift_score


def _is_eligible(
    candidate: Candidate,
    max_runtime_hours: float,
    require_verified_runtime: bool = False,
) -> bool:
    if not math.isfinite(candidate.cv_mean) or not math.isfinite(candidate.cv_std):
        return False
    if candidate.cv_std < 0:
        return False
    if candidate.cv_registry is not None and not math.isfinite(candidate.cv_registry):
        return False
    if candidate.domain_shift_score is not None and not math.isfinite(
        candidate.domain_shift_score
    ):
        return False
    if candidate.runtime_hours is not None and candidate.runtime_hours > max_runtime_hours:
        return False
    if require_verified_runtime and _candidate_verification_status(candidate) != "verified":
        return False
    return True


def select_candidates(
    candidates: Sequence[Candidate],
    max_candidates: int = 3,
    max_runtime_hours: float = 9.0,
    optimize_public_only: bool = False,
    std_penalty: float = 0.5,
    shift_weight: float = 0.3,
    drop_penalty: float = 0.5,
    require_verified_runtime: bool = False,
) -> List[SelectedCandidate]:
    if optimize_public_only:
        raise ValueError("optimizing solely by public LB is prohibited")
    if max_candidates <= 0:
        return []

    eligible = [
        c
        for c in candidates
        if _is_eligible(
            c,
            max_runtime_hours=max_runtime_hours,
            require_verified_runtime=require_verified_runtime,
        )
    ]
    if not eligible:
        return []

    selected: List[SelectedCandidate] = []
    chosen_ids = set()

    best_cv = max(eligible, key=lambda c: (c.cv_mean, -c.cv_std))
    selected.append(
        SelectedCandidate(
            role="best_cv",
            candidate=best_cv,
            composite_score=compute_stability_score(
                best_cv,
                std_penalty=std_penalty,
                shift_weight=shift_weight,
                drop_penalty=drop_penalty,
            ),
            rationale=(
                f"highest CV mean ({best_cv.cv_mean:.5f}, std={best_cv.cv_std:.5f})"
            ),
            verification_status=_candidate_verification_status(best_cv),
        )
    )
    chosen_ids.add(best_cv.experiment_id)

    if len(selected) < max_candidates:
        remaining = [c for c in eligible if c.experiment_id not in chosen_ids]
        if remaining:
            most_robust = max(
                remaining,
                key=lambda c: (
                    compute_stability_score(
                        c,
                        std_penalty=std_penalty,
                        shift_weight=shift_weight,
                        drop_penalty=drop_penalty,
                    ),
                    -c.cv_std,
                    c.cv_mean,
                ),
            )
            robust_score = compute_stability_score(
                most_robust,
                std_penalty=std_penalty,
                shift_weight=shift_weight,
                drop_penalty=drop_penalty,
            )
            selected.append(
                SelectedCandidate(
                    role="most_robust",
                    candidate=most_robust,
                    composite_score=robust_score,
                    rationale=(
                        f"highest stability score ({robust_score:.5f}, "
                        f"cv_mean={most_robust.cv_mean:.5f}, cv_std={most_robust.cv_std:.5f})"
                    ),
                    verification_status=_candidate_verification_status(most_robust),
                )
            )
            chosen_ids.add(most_robust.experiment_id)

    if len(selected) < max_candidates:
        ensembles = [
            c
            for c in eligible
            if c.is_ensemble and c.experiment_id not in chosen_ids
        ]
        if ensembles:
            best_ens = max(
                ensembles,
                key=lambda c: (
                    compute_stability_score(
                        c,
                        std_penalty=std_penalty,
                        shift_weight=shift_weight,
                        drop_penalty=drop_penalty,
                    ),
                    c.cv_mean,
                    -c.cv_std,
                ),
            )
            ens_score = compute_stability_score(
                best_ens,
                std_penalty=std_penalty,
                shift_weight=shift_weight,
                drop_penalty=drop_penalty,
            )
            selected.append(
                SelectedCandidate(
                    role="principled_ensemble",
                    candidate=best_ens,
                    composite_score=ens_score,
                    rationale=(
                        f"top ensemble by stability score ({ens_score:.5f}, "
                        f"cv_mean={best_ens.cv_mean:.5f}, cv_std={best_ens.cv_std:.5f})"
                    ),
                    verification_status=_candidate_verification_status(best_ens),
                )
            )
            chosen_ids.add(best_ens.experiment_id)

    return selected[:max_candidates]
