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

    def _append_cv_result(self, row: Dict[str, Any]) -> None:
        self.cv_results_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = (
            not self.cv_results_path.exists()
            or self.cv_results_path.stat().st_size == 0
        )
        with self.cv_results_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CV_RESULT_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def record_run(
        self,
        run_record: Dict[str, Any],
        fold_records: List[Dict[str, Any]],
        oof_by_seed: Optional[Dict[int, np.ndarray]] = None,
    ) -> Path:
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

        seeds_val = stored_record.get("seeds", [])
        seeds_str = ",".join(str(s) for s in seeds_val) if isinstance(seeds_val, list) else str(seeds_val)
        cv_row = {
            "experiment_id": run_id,
            "timestamp": timestamp,
            "model_name": stored_record.get("model", ""),
            "config_hash": stored_record.get("config_hash", ""),
            "code_version": stored_record.get("code_version", ""),
            "cv_mean": "" if stored_record.get("c_registry") is None else f"{float(stored_record['c_registry']):.6f}",
            "cv_std": "" if stored_record.get("c_registry_std") is None else f"{float(stored_record['c_registry_std']):.6f}",
            "domain_shift_score": "",
            "runtime_seconds": "" if stored_record.get("runtime_sec") is None else f"{float(stored_record['runtime_sec']):.4f}",
            "seeds": seeds_str,
            "n_folds": stored_record.get("n_folds", ""),
            "status": stored_record.get("state", "completed"),
        }
        self._append_cv_result(cv_row)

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
