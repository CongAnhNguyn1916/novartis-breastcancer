import subprocess
from types import SimpleNamespace

from kaggle_manager.quota_checker import check_quota, list_submissions


def _make_runner(returncode=0, stdout="", stderr=""):
    def _runner(*args, **kwargs):
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    return _runner


def test_quota_ok_json():
    runner = _make_runner(
        returncode=0,
        stdout='{"daily_limit": 3, "daily_used": 1, "remaining_daily": 2}',
    )
    status = check_quota("novartis-breastcancer", runner=runner)
    assert status.status == "ok"
    assert status.daily_limit == 3
    assert status.daily_used == 1
    assert status.remaining_daily == 2
    assert status.cli_supported is True
    assert status.can_submit is True
    assert status.blocks_auto_submit is False


def test_quota_ok_text():
    runner = _make_runner(
        returncode=0,
        stdout="Daily submissions used: 1 / 3\n2 remaining today",
    )
    status = check_quota("novartis-breastcancer", runner=runner)
    assert status.status == "ok"
    assert status.daily_limit == 3
    assert status.daily_used == 1
    assert status.remaining_daily == 2
    assert status.can_submit is True


def test_quota_exhausted_json():
    runner = _make_runner(
        returncode=0,
        stdout='{"daily_limit": 3, "daily_used": 3, "remaining_daily": 0}',
    )
    status = check_quota("novartis-breastcancer", runner=runner)
    assert status.status == "exhausted"
    assert status.remaining_daily == 0
    assert status.can_submit is False
    assert status.blocks_auto_submit is True


def test_quota_exhausted_ratio_text():
    runner = _make_runner(returncode=0, stdout="Submissions today: 3/3")
    status = check_quota("novartis-breastcancer", runner=runner)
    assert status.status == "exhausted"
    assert status.daily_limit == 3
    assert status.daily_used == 3
    assert status.remaining_daily == 0
    assert status.blocks_auto_submit is True


def test_quota_cli_missing():
    def _missing(*args, **kwargs):
        raise FileNotFoundError("kaggle not found")

    status = check_quota("novartis-breastcancer", runner=_missing)
    assert status.status == "unknown"
    assert status.remaining_daily is None
    assert status.cli_supported is False
    assert status.blocks_auto_submit is True


def test_quota_cli_timeout():
    def _timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=30)

    status = check_quota("novartis-breastcancer", runner=_timeout)
    assert status.status == "unknown"
    assert status.remaining_daily is None
    assert status.blocks_auto_submit is True


def test_quota_api_error():
    runner = _make_runner(returncode=1, stderr="500 Internal Server Error")
    status = check_quota("novartis-breastcancer", runner=runner)
    assert status.status == "unknown"
    assert status.remaining_daily is None
    assert status.blocks_auto_submit is True


def test_quota_auth_error():
    runner = _make_runner(returncode=1, stderr="401 Unauthorized: missing kaggle.json")
    status = check_quota("novartis-breastcancer", runner=runner)
    assert status.status == "unknown"
    assert "authentication" in status.message.lower()
    assert status.blocks_auto_submit is True


def test_quota_unsupported_subcommand():
    runner = _make_runner(
        returncode=2,
        stderr="usage: kaggle competitions ...\ninvalid choice: 'submission-limits'",
    )
    status = check_quota("novartis-breastcancer", runner=runner)
    assert status.status == "unknown"
    assert status.cli_supported is False
    assert status.blocks_auto_submit is True


def test_quota_unparseable_output():
    runner = _make_runner(returncode=0, stdout="unexpected output without numbers")
    status = check_quota("novartis-breastcancer", runner=runner)
    assert status.status == "unknown"
    assert status.remaining_daily is None
    assert status.blocks_auto_submit is True


def test_list_submissions_ok_and_error():
    ok_runner = _make_runner(returncode=0, stdout="ref,date,description")
    ok, output = list_submissions("novartis-breastcancer", runner=ok_runner)
    assert ok is True
    assert "ref" in output

    err_runner = _make_runner(returncode=1, stderr="API error")
    ok, output = list_submissions("novartis-breastcancer", runner=err_runner)
    assert ok is False
    assert "API error" in output
