import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np


CV_RESULT_FIELDS = [
    "experiment_id",
    "timestamp",
    "model_name",
    "backend",
    "config_hash",
    "code_version",
    "cv_mean",
    "cv_std",
    "domain_shift_score",
    "runtime_seconds",
    "seeds",
    "n_folds",
    "status",
]

FOLD_FIELDS = [
    "run_id",
    "seed",
    "fold",
    "c_registry",
    "n_val",
    "n_events",
    "n_pairs",
    "runtime_sec",
]


def compute_config_hash(config: Dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _validate_run_consistency(
    run_record: Dict[str, Any],
    fold_records: List[Dict[str, Any]],
    oof_by_seed: Optional[Dict[int, np.ndarray]] = None,
) -> None:
    run_id = str(run_record["run_id"])
    seeds = sorted(int(s) for s in run_record.get("seeds", []))
    n_folds = int(run_record.get("n_folds", 0))

    if oof_by_seed is not None and seeds:
        oof_seeds = sorted(int(s) for s in oof_by_seed.keys())
        if oof_seeds != seeds:
            raise ValueError(
                f"{run_id}: oof_by_seed keys {oof_seeds} do not match run seeds {seeds}"
            )

    if not fold_records:
        return

    if seeds and n_folds > 0:
        expected_count = len(seeds) * n_folds
        if len(fold_records) != expected_count:
            raise ValueError(
                f"{run_id}: expected {expected_count} fold records, got {len(fold_records)}"
            )
        fold_seeds = sorted({int(r["seed"]) for r in fold_records})
        if fold_seeds != seeds:
            raise ValueError(
                f"{run_id}: fold_records seeds {fold_seeds} do not match run seeds {seeds}"
            )

    c_vals = [float(r["c_registry"]) for r in fold_records if r.get("c_registry") not in (None, "")]
    if len(c_vals) == len(fold_records) and c_vals:
        actual_mean = float(np.mean(c_vals))
        actual_std = float(np.std(c_vals, ddof=0))
        if run_record.get("c_registry") is not None:
            rec_mean = float(run_record["c_registry"])
            if abs(actual_mean - rec_mean) > 1e-6:
                raise ValueError(
                    f"{run_id}: c_registry={rec_mean:.6f} disagrees with fold mean={actual_mean:.6f}"
                )
        if run_record.get("c_registry_std") is not None:
            rec_std = float(run_record["c_registry_std"])
            if abs(actual_std - rec_std) > 1e-6:
                raise ValueError(
                    f"{run_id}: c_registry_std={rec_std:.6f} disagrees with fold std={actual_std:.6f}"
                )


class ExperimentTracker:
    def __init__(self, experiments_dir: Union[str, Path]) -> None:
        self.experiments_dir = Path(experiments_dir)
        self.registry_path = self.experiments_dir / "registry.json"
        self.cv_results_path = self.experiments_dir / "cv_results.csv"
        self.private_runs_dir = self.experiments_dir / "private" / "runs"

    def _load_registry(self) -> Dict[str, Any]:
        if not self.registry_path.exists():
            return {"experiments": []}
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"experiments": []}
        if not isinstance(data, dict) or "experiments" not in data:
            return {"experiments": []}
        return data

    def _write_registry(self, registry: Dict[str, Any]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    def _format_cv_row(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        seeds_val = rec.get("seeds", [])
        seeds_str = ",".join(str(s) for s in seeds_val) if isinstance(seeds_val, list) else str(seeds_val)
        return {
            "experiment_id": rec.get("run_id", ""),
            "timestamp": rec.get("timestamp", ""),
            "model_name": rec.get("model", ""),
            "backend": rec.get("backend", ""),
            "config_hash": rec.get("config_hash", ""),
            "code_version": rec.get("code_version", ""),
            "cv_mean": "" if rec.get("c_registry") is None else f"{float(rec['c_registry']):.6f}",
            "cv_std": "" if rec.get("c_registry_std") is None else f"{float(rec['c_registry_std']):.6f}",
            "domain_shift_score": "",
            "runtime_seconds": "" if rec.get("runtime_sec") is None else f"{float(rec['runtime_sec']):.4f}",
            "seeds": seeds_str,
            "n_folds": rec.get("n_folds", ""),
            "status": rec.get("state", "completed"),
        }

    def rebuild_cv_results_from_registry(self) -> Path:
        registry = self._load_registry()
        self.cv_results_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cv_results_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CV_RESULT_FIELDS)
            writer.writeheader()
            for item in registry["experiments"]:
                writer.writerow(self._format_cv_row(item))
        return self.cv_results_path

    def record_run(
        self,
        run_record: Dict[str, Any],
        fold_records: List[Dict[str, Any]],
        oof_by_seed: Optional[Dict[int, np.ndarray]] = None,
    ) -> Path:
        _validate_run_consistency(run_record, fold_records, oof_by_seed=oof_by_seed)

        run_id = str(run_record["run_id"])
        timestamp = run_record.get("timestamp") or datetime.now(timezone.utc).isoformat()
        stored_record = dict(run_record)
        stored_record["timestamp"] = timestamp

        registry = self._load_registry()
        experiments = [
            item for item in registry["experiments"] if item.get("run_id") != run_id
        ]
        experiments.append(stored_record)
        registry["experiments"] = experiments
        self._write_registry(registry)
        self.rebuild_cv_results_from_registry()

        run_dir = self.private_runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metadata.json").write_text(
            json.dumps(stored_record, indent=2), encoding="utf-8"
        )

        folds_path = run_dir / "folds.csv"
        with folds_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FOLD_FIELDS)
            writer.writeheader()
            for rec in fold_records:
                writer.writerow(
                    {
                        "run_id": run_id,
                        "seed": rec.get("seed", ""),
                        "fold": rec.get("fold", ""),
                        "c_registry": rec.get("c_registry", ""),
                        "n_val": rec.get("n_val", ""),
                        "n_events": rec.get("n_events", ""),
                        "n_pairs": rec.get("n_pairs", ""),
                        "runtime_sec": rec.get("runtime_sec", ""),
                    }
                )

        if oof_by_seed:
            arrays = {f"seed_{int(seed)}": np.asarray(preds, dtype=float) for seed, preds in oof_by_seed.items()}
            np.savez_compressed(run_dir / "oof.npz", **arrays)

        return run_dir
