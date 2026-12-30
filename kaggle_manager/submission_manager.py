import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from typing import Callable, List, Optional, Union
import uuid

import yaml

from .quota_checker import QuotaStatus, check_quota
from .runtime_checker import RuntimeChecker, RuntimeReport
from .submission_validator import ValidationResult, validate_submission


HISTORY_FIELDS = [
    "submission_id",
    "timestamp",
    "experiment_id",
    "candidate_role",
    "file_path",
    "status",
    "approved_by",
    "quota_status",
    "remaining_daily",
    "public_lb",
    "notes",
]


@dataclass(frozen=True)
class SubmissionDecision:
    allowed: bool
    submitted: bool
    status: str
    reasons: List[str] = field(default_factory=list)
    quota: Optional[QuotaStatus] = None
    validation: Optional[ValidationResult] = None
    runtime: Optional[RuntimeReport] = None


class SubmissionManager:
    def __init__(
        self,
        config_path: Union[str, Path],
        history_path: Optional[Union[str, Path]] = None,
        quota_runner: Optional[Callable] = None,
        submit_runner: Optional[Callable] = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        self.competition: str = self.config.get("competition", "novartis-breastcancer")
        submission_cfg = self.config.get("submission", {})
        runtime_cfg = self.config.get("runtime", {})
        self.max_daily: int = int(submission_cfg.get("max_daily", 3))
        self.max_final: int = int(submission_cfg.get("max_final", 2))
        self.auto_submit: bool = bool(submission_cfg.get("auto_submit", False))
        self.require_approval: bool = bool(submission_cfg.get("require_approval", True))
        self.max_hours: float = float(runtime_cfg.get("max_hours", 9.0))
        self.target_hours: float = float(runtime_cfg.get("target_hours", 7.0))
        self.internet_allowed: bool = bool(runtime_cfg.get("internet", False))
        self.history_path: Optional[Path] = Path(history_path) if history_path else None
        self.quota_runner = quota_runner
        self.submit_runner = submit_runner

    def _record_history(
        self,
        experiment_id: str,
        candidate_role: str,
        file_path: Union[str, Path],
        status: str,
        approved_by: Optional[str],
        quota: Optional[QuotaStatus],
        public_lb: Optional[float],
        notes: str,
    ) -> None:
        if self.history_path is None:
            return
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.history_path.exists() or self.history_path.stat().st_size == 0
        row = {
            "submission_id": uuid.uuid4().hex[:12],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "experiment_id": experiment_id,
            "candidate_role": candidate_role,
            "file_path": str(file_path),
            "status": status,
            "approved_by": approved_by or "",
            "quota_status": quota.status if quota else "unknown",
            "remaining_daily": (
                "" if quota is None or quota.remaining_daily is None else quota.remaining_daily
            ),
            "public_lb": "" if public_lb is None else public_lb,
            "notes": notes,
        }
        with self.history_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def prepare_and_submit(
        self,
        submission_path: Union[str, Path],
        sample_submission_path: Union[str, Path],
        experiment_id: str,
        candidate_role: str = "best_cv",
        runtime_seconds: Optional[float] = None,
        internet_enabled: bool = False,
        approved: bool = False,
        approved_by: Optional[str] = None,
        execute: bool = False,
        message: str = "",
        public_lb: Optional[float] = None,
    ) -> SubmissionDecision:
        reasons: List[str] = []

        if internet_enabled and not self.internet_allowed:
            reasons.append("competition rule violation: internet must be disabled")

        runtime_report: Optional[RuntimeReport] = None
        if runtime_seconds is not None:
            checker = RuntimeChecker(
                target_hours=self.target_hours,
                max_hours=self.max_hours,
            )
            runtime_report = checker.evaluate(runtime_seconds, label=experiment_id)
            if runtime_report.status == "exceeded":
                reasons.append(runtime_report.message)

        validation = validate_submission(
            submission_path=submission_path,
            sample_submission_path=sample_submission_path,
        )
        if not validation.is_valid:
            reasons.extend(validation.errors)

        quota = check_quota(
            competition=self.competition,
            max_daily_fallback=self.max_daily,
            runner=self.quota_runner,
        )
        if quota.blocks_auto_submit:
            reasons.append(f"quota check blocked submission: {quota.message}")

        if reasons:
            decision = SubmissionDecision(
                allowed=False,
                submitted=False,
                status="blocked",
                reasons=reasons,
                quota=quota,
                validation=validation,
                runtime=runtime_report,
            )
            self._record_history(
                experiment_id=experiment_id,
                candidate_role=candidate_role,
                file_path=submission_path,
                status=decision.status,
                approved_by=approved_by,
                quota=quota,
                public_lb=public_lb,
                notes="; ".join(reasons),
            )
            return decision

        has_approval = bool(approved and approved_by and approved_by.strip())
        if self.require_approval and not has_approval:
            msg = "explicit approval and approver identity required before submission"
            decision = SubmissionDecision(
                allowed=False,
                submitted=False,
                status="awaiting_approval",
                reasons=[msg],
                quota=quota,
                validation=validation,
                runtime=runtime_report,
            )
            self._record_history(
                experiment_id=experiment_id,
                candidate_role=candidate_role,
                file_path=submission_path,
                status=decision.status,
                approved_by=approved_by,
                quota=quota,
                public_lb=public_lb,
                notes=msg,
            )
            return decision

        if not execute:
            msg = "dry run passed all checks; set execute=True to submit"
            decision = SubmissionDecision(
                allowed=True,
                submitted=False,
                status="dry_run",
                reasons=[msg],
                quota=quota,
                validation=validation,
                runtime=runtime_report,
            )
            self._record_history(
                experiment_id=experiment_id,
                candidate_role=candidate_role,
                file_path=submission_path,
                status=decision.status,
                approved_by=approved_by,
                quota=quota,
                public_lb=public_lb,
                notes=msg,
            )
            return decision

        exec_runner = self.submit_runner or subprocess.run
        submit_message = message or f"{experiment_id} ({candidate_role})"
        cmd = [
            "kaggle",
            "competitions",
            "submit",
            "-c",
            self.competition,
            "-f",
            str(submission_path),
            "-m",
            submit_message,
        ]
        try:
            proc = exec_runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except Exception as exc:
            err_msg = f"submission command failed: {exc}"
            decision = SubmissionDecision(
                allowed=True,
                submitted=False,
                status="failed",
                reasons=[err_msg],
                quota=quota,
                validation=validation,
                runtime=runtime_report,
            )
            self._record_history(
                experiment_id=experiment_id,
                candidate_role=candidate_role,
                file_path=submission_path,
                status=decision.status,
                approved_by=approved_by,
                quota=quota,
                public_lb=public_lb,
                notes=err_msg,
            )
            return decision

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            err_msg = f"submission rejected by CLI: {detail}"
            decision = SubmissionDecision(
                allowed=True,
                submitted=False,
                status="failed",
                reasons=[err_msg],
                quota=quota,
                validation=validation,
                runtime=runtime_report,
            )
            self._record_history(
                experiment_id=experiment_id,
                candidate_role=candidate_role,
                file_path=submission_path,
                status=decision.status,
                approved_by=approved_by,
                quota=quota,
                public_lb=public_lb,
                notes=err_msg,
            )
            return decision

        ok_msg = (proc.stdout or "submitted").strip()
        decision = SubmissionDecision(
            allowed=True,
            submitted=True,
            status="submitted",
            reasons=[ok_msg],
            quota=quota,
            validation=validation,
            runtime=runtime_report,
        )
        self._record_history(
            experiment_id=experiment_id,
            candidate_role=candidate_role,
            file_path=submission_path,
            status=decision.status,
            approved_by=approved_by,
            quota=quota,
            public_lb=public_lb,
            notes=ok_msg,
        )
        return decision
