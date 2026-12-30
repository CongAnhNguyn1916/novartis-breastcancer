import csv
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from kaggle_manager.submission_manager import SubmissionManager
from src.data.paths import resolve_config_path


CONFIG_PATH = resolve_config_path("competition.yaml")
SYNTHETIC_IDS = [f"SUBJ_{i:03d}" for i in range(1, 7)]


def _make_runner(returncode=0, stdout="", stderr="", calls=None):
    def _runner(*args, **kwargs):
        if calls is not None:
            calls.append(args[0])
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    return _runner


def _make_sample(tmp_path: Path) -> Path:
    sample_path = tmp_path / "sample_submission.csv"
    pd.DataFrame({"USUBJID": SYNTHETIC_IDS, "prediction": [0.0] * 6}).to_csv(
        sample_path, index=False
    )
    return sample_path


def _write_valid_sub(sample_path: Path, path: Path) -> Path:
    df = pd.read_csv(sample_path)
    df["prediction"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    df.to_csv(path, index=False)
    return path


def test_default_call_does_not_submit(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = _write_valid_sub(sample_path, tmp_path / "sub.csv")
    submit_calls = []
    manager = SubmissionManager(
        config_path=CONFIG_PATH,
        history_path=tmp_path / "history.csv",
        quota_runner=_make_runner(stdout='{"daily_limit": 3, "daily_used": 0, "remaining_daily": 3}'),
        submit_runner=_make_runner(stdout="ok", calls=submit_calls),
    )
    decision = manager.prepare_and_submit(
        submission_path=sub_path,
        sample_submission_path=sample_path,
        experiment_id="exp_01",
    )
    assert decision.submitted is False
    assert decision.status == "awaiting_approval"
    assert submit_calls == []


def test_blocks_when_quota_exhausted(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = _write_valid_sub(sample_path, tmp_path / "sub.csv")
    submit_calls = []
    manager = SubmissionManager(
        config_path=CONFIG_PATH,
        quota_runner=_make_runner(stdout='{"daily_limit": 3, "daily_used": 3, "remaining_daily": 0}'),
        submit_runner=_make_runner(stdout="ok", calls=submit_calls),
    )
    decision = manager.prepare_and_submit(
        submission_path=sub_path,
        sample_submission_path=sample_path,
        experiment_id="exp_01",
        approved=True,
        approved_by="reviewer",
        execute=True,
    )
    assert decision.submitted is False
    assert decision.status == "blocked"
    assert submit_calls == []


def test_blocks_when_quota_unknown(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = _write_valid_sub(sample_path, tmp_path / "sub.csv")
    submit_calls = []
    manager = SubmissionManager(
        config_path=CONFIG_PATH,
        quota_runner=_make_runner(returncode=1, stderr="API unavailable"),
        submit_runner=_make_runner(stdout="ok", calls=submit_calls),
    )
    decision = manager.prepare_and_submit(
        submission_path=sub_path,
        sample_submission_path=sample_path,
        experiment_id="exp_01",
        approved=True,
        approved_by="reviewer",
        execute=True,
    )
    assert decision.submitted is False
    assert decision.status == "blocked"
    assert decision.quota.status == "unknown"
    assert submit_calls == []


def test_blocks_when_validation_fails(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = tmp_path / "bad.csv"
    df = pd.read_csv(sample_path)
    df["prediction"] = [0.1, float("nan"), 0.3, 0.4, 0.5, 0.6]
    df.to_csv(sub_path, index=False)

    manager = SubmissionManager(
        config_path=CONFIG_PATH,
        quota_runner=_make_runner(stdout='{"daily_limit": 3, "daily_used": 0, "remaining_daily": 3}'),
    )
    decision = manager.prepare_and_submit(
        submission_path=sub_path,
        sample_submission_path=sample_path,
        experiment_id="exp_bad",
        approved=True,
        approved_by="reviewer",
        execute=True,
    )
    assert decision.submitted is False
    assert decision.status == "blocked"
    assert any("nan" in r.lower() for r in decision.reasons)


def test_blocks_when_runtime_exceeded_or_internet_enabled(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = _write_valid_sub(sample_path, tmp_path / "sub.csv")
    manager = SubmissionManager(
        config_path=CONFIG_PATH,
        quota_runner=_make_runner(stdout='{"daily_limit": 3, "daily_used": 0, "remaining_daily": 3}'),
    )
    decision = manager.prepare_and_submit(
        submission_path=sub_path,
        sample_submission_path=sample_path,
        experiment_id="exp_slow",
        runtime_seconds=9.5 * 3600.0,
        internet_enabled=True,
        approved=True,
        approved_by="reviewer",
        execute=True,
    )
    assert decision.submitted is False
    assert decision.status == "blocked"
    assert any("internet" in r.lower() for r in decision.reasons)
    assert any("runtime" in r.lower() for r in decision.reasons)


def test_dry_run_with_approval(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = _write_valid_sub(sample_path, tmp_path / "sub.csv")
    submit_calls = []
    manager = SubmissionManager(
        config_path=CONFIG_PATH,
        quota_runner=_make_runner(stdout='{"daily_limit": 3, "daily_used": 1, "remaining_daily": 2}'),
        submit_runner=_make_runner(stdout="ok", calls=submit_calls),
    )
    decision = manager.prepare_and_submit(
        submission_path=sub_path,
        sample_submission_path=sample_path,
        experiment_id="exp_01",
        approved=True,
        approved_by="lead",
        execute=False,
    )
    assert decision.allowed is True
    assert decision.submitted is False
    assert decision.status == "dry_run"
    assert submit_calls == []


def test_submit_executes_and_logs_history(tmp_path):
    sample_path = _make_sample(tmp_path)
    sub_path = _write_valid_sub(sample_path, tmp_path / "sub.csv")
    history_path = tmp_path / "submission_history.csv"
    submit_calls = []
    manager = SubmissionManager(
        config_path=CONFIG_PATH,
        history_path=history_path,
        quota_runner=_make_runner(stdout='{"daily_limit": 3, "daily_used": 1, "remaining_daily": 2}'),
        submit_runner=_make_runner(stdout="Successfully submitted", calls=submit_calls),
    )
    decision = manager.prepare_and_submit(
        submission_path=sub_path,
        sample_submission_path=sample_path,
        experiment_id="exp_final",
        candidate_role="best_cv",
        runtime_seconds=2.0 * 3600.0,
        approved=True,
        approved_by="lead",
        execute=True,
        message="baseline ridge",
    )
    assert decision.allowed is True
    assert decision.submitted is True
    assert decision.status == "submitted"
    assert len(submit_calls) == 1
    assert submit_calls[0][:4] == ["kaggle", "competitions", "submit", "-c"]

    with history_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["experiment_id"] == "exp_final"
    assert rows[0]["status"] == "submitted"
    assert rows[0]["approved_by"] == "lead"
    assert rows[0]["remaining_daily"] == "2"
