import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _set_thread_env(threads: int) -> None:
    val = str(max(1, int(threads)))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = val


def _parse_seeds(raw: str) -> List[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _get_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _build_model_factory(model_name: str, alpha: float):
    from src.models.baseline import RidgeSurvivalRiskModel
    from src.models.cox_ridge import CoxRidgeModel

    if model_name == "ridge_baseline":
        return lambda: RidgeSurvivalRiskModel(alpha=alpha)
    if model_name == "cox_l2":
        return lambda: CoxRidgeModel(l2=alpha)
    raise ValueError(f"unsupported model: {model_name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model", choices=("ridge_baseline", "cox_l2"), default="cox_l2")
    parser.add_argument("--feature-mode", choices=("main", "main_plus_aux"), default="main")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seeds", default="17,43,71")
    parser.add_argument("--split-path", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--hypothesis", default="")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    _set_thread_env(args.threads)

    import pandas as pd
    from src.data.contracts import (
        validate_aux_directory,
        validate_feature_columns,
        validate_main_tables,
    )
    from src.data.paths import compute_dataset_hash, resolve_data_dir
    from src.features.pipeline import build_feature_matrix
    from src.tracking.registry import ExperimentTracker, compute_config_hash
    from src.validation.cv import repeated_cv_evaluate
    from src.validation.splits import create_fixed_splits, load_splits, save_splits

    t_start = time.monotonic()
    data_dir = resolve_data_dir(args.data_dir)
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    if not train_path.is_file():
        raise FileNotFoundError(f"train.csv not found in {data_dir}")

    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path) if test_path.is_file() else None

    main_report = validate_main_tables(train_raw, test_raw)
    if not main_report.is_valid:
        raise ValueError(f"main table contract violation: {main_report.errors}")

    aux_dir = data_dir / "train" if args.feature_mode == "main_plus_aux" else None
    if aux_dir is not None:
        aux_report = validate_aux_directory(aux_dir, valid_ids=train_raw["USUBJID"])
        if not aux_report.is_valid:
            raise ValueError(f"aux table contract violation: {aux_report.errors}")

    train_df, feature_cols = build_feature_matrix(
        main_df=train_raw,
        aux_dir=aux_dir,
        feature_mode=args.feature_mode,
    )
    feat_report = validate_feature_columns(feature_cols)
    if not feat_report.is_valid:
        raise ValueError(f"feature column violation: {feat_report.errors}")

    dataset_hash = compute_dataset_hash(data_dir)
    seeds = _parse_seeds(args.seeds)

    split_path = (
        Path(args.split_path)
        if args.split_path
        else PROJECT_ROOT / "experiments" / "private" / "splits" / "fixed_v2.json"
    )
    if not split_path.is_absolute():
        split_path = (PROJECT_ROOT / split_path).resolve()

    if split_path.is_file():
        split_artifact = load_splits(
            split_path,
            expected_dataset_hash=dataset_hash,
            expected_n_samples=len(train_df),
        )
    else:
        split_artifact = create_fixed_splits(
            df=train_df,
            n_folds=args.n_folds,
            seeds=seeds,
            max_time_bins=4,
            dataset_hash=dataset_hash,
            split_id=split_path.stem,
        )
        save_splits(split_artifact, split_path)

    active_artifact = split_artifact
    if sorted(seeds) != sorted(split_artifact["seeds"]):
        requested = {str(s): split_artifact["folds"][str(s)] for s in seeds if str(s) in split_artifact["folds"]}
        if len(requested) != len(seeds):
            raise ValueError(
                f"requested seeds {seeds} are not all present in split artifact {split_artifact['seeds']}"
            )
        active_artifact = dict(split_artifact)
        active_artifact["seeds"] = seeds
        active_artifact["folds"] = requested

    model_factory = _build_model_factory(args.model, args.alpha)
    cv_res = repeated_cv_evaluate(
        df=train_df,
        model_factory=model_factory,
        feature_cols=feature_cols,
        n_folds=active_artifact["n_folds"],
        seeds=active_artifact["seeds"],
        split_artifact=active_artifact,
    )

    elapsed_total = float(time.monotonic() - t_start)
    config = {
        "model": args.model,
        "alpha": args.alpha,
        "feature_mode": args.feature_mode,
        "n_features": len(feature_cols),
        "n_folds": active_artifact["n_folds"],
        "seeds": active_artifact["seeds"],
        "split_id": active_artifact["split_id"],
        "metric_id": cv_res["metric_id"],
        "threads": args.threads,
    }
    config_hash = compute_config_hash(config)
    run_id = args.run_id or f"V2-{args.model}-{args.feature_mode}-{config_hash[:8]}"

    run_record = {
        "run_id": run_id,
        "dataset_hash": dataset_hash,
        "split_id": active_artifact["split_id"],
        "stratification": active_artifact.get("stratification"),
        "config_hash": config_hash,
        "code_version": _get_git_sha(),
        "feature_set": args.feature_mode,
        "n_features": len(feature_cols),
        "model": args.model,
        "alpha": args.alpha,
        "metric_id": cv_res["metric_id"],
        "seeds": active_artifact["seeds"],
        "n_folds": active_artifact["n_folds"],
        "c_registry": cv_res["c_registry_mean"],
        "c_registry_std": cv_res["c_registry_std"],
        "c_trial": None,
        "official_score": None,
        "stress": {},
        "runtime_sec": elapsed_total,
        "peak_ram_mb": None,
        "hypothesis": args.hypothesis,
        "state": "completed",
    }

    tracker = ExperimentTracker(PROJECT_ROOT / "experiments")
    tracker.record_run(
        run_record=run_record,
        fold_records=cv_res["fold_records"],
        oof_by_seed=cv_res["oof_by_seed"],
    )

    summary = {
        "run_id": run_id,
        "model": args.model,
        "alpha": args.alpha,
        "feature_mode": args.feature_mode,
        "n_features": len(feature_cols),
        "split_id": active_artifact["split_id"],
        "stratification": active_artifact.get("stratification"),
        "metric_id": cv_res["metric_id"],
        "c_registry": round(cv_res["c_registry_mean"], 6),
        "c_registry_std": round(cv_res["c_registry_std"], 6),
        "c_trial": None,
        "official_score": None,
        "runtime_sec": round(elapsed_total, 4),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
