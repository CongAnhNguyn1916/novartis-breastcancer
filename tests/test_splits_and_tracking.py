import csv
import json

import numpy as np
import pandas as pd
import pytest

from src.tracking.registry import ExperimentTracker, compute_config_hash
from src.validation.splits import (
    create_fixed_splits,
    load_splits,
    save_splits,
    verify_splits,
)


def _make_synthetic_df(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "USUBJID": [f"P_{i:04d}" for i in range(n)],
            "PROGRESS": rng.integers(0, 2, size=n),
            "PROGRESSDAY": rng.uniform(100.0, 2000.0, size=n),
        }
    )


def test_fixed_splits_coverage_determinism_and_no_ids(tmp_path):
    df = _make_synthetic_df(120)
    a1 = create_fixed_splits(df, n_folds=5, seeds=(17, 43, 71), dataset_hash="abc123")
    a2 = create_fixed_splits(df, n_folds=5, seeds=(17, 43, 71), dataset_hash="abc123")
    assert a1 == a2
    assert a1["time_bins"] >= 2

    split_path = tmp_path / "fixed_v2.json"
    save_splits(a1, split_path)
    raw_text = split_path.read_text(encoding="utf-8")
    assert "P_0001" not in raw_text

    loaded = load_splits(split_path, expected_dataset_hash="abc123", expected_n_samples=120)
    assert loaded == a1

    with pytest.raises(ValueError):
        load_splits(split_path, expected_dataset_hash="wrong_hash", expected_n_samples=120)


def test_fixed_splits_fallback_for_small_stratum():
    df = pd.DataFrame(
        {
            "PROGRESS": [1] * 6 + [0] * 6,
            "PROGRESSDAY": np.linspace(100.0, 500.0, 12),
        }
    )
    artifact = create_fixed_splits(df, n_folds=5, seeds=(17,), max_time_bins=4)
    assert artifact["time_bins"] == 1
    assert artifact["stratification"] == "event_only"
    verify_splits(artifact, len(df))


def test_verify_splits_catches_overlap():
    df = _make_synthetic_df(40)
    artifact = create_fixed_splits(df, n_folds=5, seeds=(17,))
    bad = json.loads(json.dumps(artifact))
    bad["folds"]["17"][0]["train_indices"].append(bad["folds"]["17"][0]["val_indices"][0])
    with pytest.raises(ValueError):
        verify_splits(bad, len(df))


def test_experiment_tracker_records_registry_csv_and_private_artifacts(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments")
    cfg_hash = compute_config_hash({"model": "cox_l2", "l2": 1.0})
    run_record = {
        "run_id": "V2-TEST-001",
        "dataset_hash": "deadbeef",
        "split_id": "fixed_v2",
        "config_hash": cfg_hash,
        "code_version": "testsha",
        "model": "cox_l2",
        "seeds": [17],
        "n_folds": 1,
        "c_registry": 0.61,
        "c_registry_std": 0.0,
        "c_trial": None,
        "official_score": None,
        "backend": "scipy_cox_breslow_l2",
        "runtime_sec": 1.25,
        "state": "completed",
    }
    fold_records = [
        {"seed": 17, "fold": 0, "c_registry": 0.61, "n_val": 24, "n_events": 12, "n_pairs": 180}
    ]
    oof_by_seed = {17: np.linspace(0.0, 1.0, 24)}
    run_dir = tracker.record_run(run_record, fold_records, oof_by_seed=oof_by_seed)

    assert tracker.registry_path.is_file()
    assert tracker.cv_results_path.is_file()
    assert (run_dir / "metadata.json").is_file()
    assert (run_dir / "folds.csv").is_file()
    assert (run_dir / "oof.npz").is_file()

    with tracker.cv_results_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["experiment_id"] == "V2-TEST-001"
