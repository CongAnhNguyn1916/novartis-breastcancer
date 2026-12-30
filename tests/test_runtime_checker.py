import json

import pytest

from kaggle_manager.runtime_checker import RuntimeChecker


class _FakeClock:
    def __init__(self, current=0.0):
        self.current = float(current)

    def __call__(self):
        return self.current


def test_runtime_ok():
    checker = RuntimeChecker(target_hours=7.0, max_hours=9.0)
    report = checker.evaluate(6.5 * 3600.0, label="cv_run")
    assert report.status == "ok"
    assert report.elapsed_hours == pytest.approx(6.5)


def test_runtime_warning_over_target():
    checker = RuntimeChecker(target_hours=7.0, max_hours=9.0)
    report = checker.evaluate(7.5 * 3600.0, label="train_run")
    assert report.status == "warning"
    assert "7.50h" in report.message


def test_runtime_exceeded_over_max():
    checker = RuntimeChecker(target_hours=7.0, max_hours=9.0)
    report = checker.evaluate(9.2 * 3600.0, label="long_run")
    assert report.status == "exceeded"
    assert "9.20h" in report.message


def test_runtime_track_and_save_log(tmp_path):
    clock = _FakeClock(100.0)
    checker = RuntimeChecker(target_hours=7.0, max_hours=9.0, clock=clock)
    with checker.track("ensemble"):
        clock.current += 8.0 * 3600.0

    assert len(checker.reports) == 1
    assert checker.reports[0].status == "warning"

    log_path = tmp_path / "runtime_log.json"
    checker.save_log(log_path)
    saved = json.loads(log_path.read_text(encoding="utf-8"))
    assert saved["target_hours"] == 7.0
    assert saved["max_hours"] == 9.0
    assert saved["reports"][0]["label"] == "ensemble"
    assert saved["reports"][0]["status"] == "warning"


def test_runtime_checkpoint():
    clock = _FakeClock(0.0)
    checker = RuntimeChecker(target_hours=7.0, max_hours=9.0, clock=clock)
    checker.start("fold_loop")
    clock.current = 1.0 * 3600.0
    report = checker.checkpoint("fold_1")
    assert report.status == "ok"
    assert report.elapsed_hours == pytest.approx(1.0)


def test_runtime_invalid_thresholds():
    with pytest.raises(ValueError):
        RuntimeChecker(target_hours=10.0, max_hours=9.0)
