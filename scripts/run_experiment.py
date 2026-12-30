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


def _parse_blocks(raw: str) -> List[str]:
    return [part.strip().lower() for part in raw.split(",") if part.strip()]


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


def _build_model_factory(
    model_name: str,
    alpha: float,
    use_schema_preprocessor: bool = False,
    add_missing_indicators: bool = False,
):
    from src.models.baseline import RidgeSurvivalRiskModel
    from src.models.cox_ridge import CoxRidgeModel
    from src.models.survival_forest import RandomSurvivalForestModel
    from src.models.xgb_aft import XGBAFTModel
    from src.models.xgb_cox import XGBCoxModel

    if model_name == "ridge_baseline":
        return lambda: RidgeSurvivalRiskModel(alpha=alpha)
    if model_name == "cox_l2":
        return lambda: CoxRidgeModel(
            l2=alpha,
            use_schema_preprocessor=use_schema_preprocessor,
            add_missing_indicators=add_missing_indicators,
        )
    if model_name == "xgb_cox":
        return lambda: XGBCoxModel(
            l2_leaf=alpha,
            use_schema_preprocessor=use_schema_preprocessor,
        )
    if model_name == "xgb_aft":
        return lambda: XGBAFTModel(
            l2=alpha,
            use_schema_preprocessor=use_schema_preprocessor,
        )
    if model_name == "rsf":
        return lambda: RandomSurvivalForestModel(
            use_schema_preprocessor=use_schema_preprocessor,
        )
    raise ValueError(f"unsupported model: {model_name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--model",
        choices=("ridge_baseline", "cox_l2", "xgb_cox", "xgb_aft", "rsf"),
        default="cox_l2",
    )
    parser.add_argument("--feature-mode", choices=("main", "main_plus_aux"), default="main")
    parser.add_argument("--blocks", default=None)
    parser.add_argument("--include-process", action="store_true")
    parser.add_argument("--drop-ae-block", action="store_true")
    parser.add_argument("--use-schema-preprocessor", action="store_true")
    parser.add_argument("--add-missing-indicators", action="store_true")
    parser.add_argument("--run-stress", action="store_true")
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
    from src.features.pipeline import build_feature_matrix, build_v2_feature_matrix
    from src.tracking.registry import ExperimentTracker, compute_config_hash
    from src.validation.cv import repeated_cv_evaluate
    from src.validation.splits import create_fixed_splits, load_splits, save_splits
    from src.validation.stress import run_stress_suite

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

    blocks = _parse_blocks(args.blocks) if args.blocks else None
    block_map = {}
    if blocks is not None:
        need_aux = any(b != "main" for b in blocks)
        aux_dir = data_dir / "train" if need_aux else None
        if aux_dir is not None:
            aux_report = validate_aux_directory(aux_dir, valid_ids=train_raw["USUBJID"])
            if not aux_report.is_valid:
                raise ValueError(f"aux table contract violation: {aux_report.errors}")
        train_df, feature_cols, block_map = build_v2_feature_matrix(
            main_df=train_raw,
            aux_dir=aux_dir,
            blocks=blocks,
            include_process=args.include_process,
            drop_ae_block=args.drop_ae_block,
        )
        feature_set_label = ",".join(blocks)
        if args.include_process:
            feature_set_label += "+proc"
        if args.drop_ae_block:
            feature_set_label += "-ae"
    else:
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
        block_map = {"main": list(feature_cols)}
        feature_set_label = args.feature_mode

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
        requested = {
            str(s): split_artifact["folds"][str(s)]
            for s in seeds
            if str(s) in split_artifact["folds"]
        }
        if len(requested) != len(seeds):
            raise ValueError(
                f"requested seeds {seeds} are not all present in split artifact {split_artifact['seeds']}"
            )
        active_artifact = dict(split_artifact)
        active_artifact["seeds"] = seeds
        active_artifact["folds"] = requested

    model_factory = _build_model_factory(
        model_name=args.model,
        alpha=args.alpha,
        use_schema_preprocessor=args.use_schema_preprocessor,
        add_missing_indicators=args.add_missing_indicators,
    )
    cv_res = repeated_cv_evaluate(
        df=train_df,
        model_factory=model_factory,
        feature_cols=feature_cols,
        n_folds=active_artifact["n_folds"],
        seeds=active_artifact["seeds"],
        split_artifact=active_artifact,
    )

    stress_summary = {}
    if args.run_stress:
        stress_res = run_stress_suite(
            df=train_df,
            feature_cols=feature_cols,
            block_map=block_map,
            model_factory=model_factory,
            split_artifact=active_artifact,
            seed=active_artifact["seeds"][0],
        )
        stress_summary = {
            "mean_stress_c": stress_res["mean_stress_c"],
            "worst_drop": stress_res["worst_drop"],
            "missing_block": stress_res["missing_block"]["scenarios"],
            "measurement_noise": stress_res["measurement_noise"]["scenarios"],
            "selection_slices": stress_res["selection_slices"]["slices"],
        }

    import importlib.util

    if args.model == "xgb_cox":
        backend_name = (
            "xgboost" if importlib.util.find_spec("xgboost") else "sklearn_gb_cox_fallback"
        )
    elif args.model == "xgb_aft":
        backend_name = (
            "xgboost" if importlib.util.find_spec("xgboost") else "scipy_lognormal_aft_fallback"
        )
    elif args.model == "rsf":
        backend_name = (
            "sksurv" if importlib.util.find_spec("sksurv") else "nelson_aalen_forest_fallback"
        )
    else:
        backend_name = args.model
    elapsed_total = float(time.monotonic() - t_start)

    config = {
        "model": args.model,
        "alpha": args.alpha,
        "feature_set": feature_set_label,
        "blocks": blocks,
        "include_process": bool(args.include_process),
        "drop_ae_block": bool(args.drop_ae_block),
        "use_schema_preprocessor": bool(args.use_schema_preprocessor),
        "add_missing_indicators": bool(args.add_missing_indicators),
        "n_features": len(feature_cols),
        "n_folds": active_artifact["n_folds"],
        "seeds": active_artifact["seeds"],
        "split_id": active_artifact["split_id"],
        "metric_id": cv_res["metric_id"],
        "threads": args.threads,
    }
    config_hash = compute_config_hash(config)
    run_id = args.run_id or f"V2-{args.model}-{feature_set_label}-{config_hash[:8]}"

    run_record = {
        "run_id": run_id,
        "dataset_hash": dataset_hash,
        "split_id": active_artifact["split_id"],
        "stratification": active_artifact.get("stratification"),
        "config_hash": config_hash,
        "code_version": _get_git_sha(),
        "feature_set": feature_set_label,
        "blocks": blocks,
        "include_process": bool(args.include_process),
        "drop_ae_block": bool(args.drop_ae_block),
        "use_schema_preprocessor": bool(args.use_schema_preprocessor),
        "add_missing_indicators": bool(args.add_missing_indicators),
        "n_features": len(feature_cols),
        "model": args.model,
        "backend": backend_name,
        "alpha": args.alpha,
        "metric_id": cv_res["metric_id"],
        "seeds": active_artifact["seeds"],
        "n_folds": active_artifact["n_folds"],
        "c_registry": cv_res["c_registry_mean"],
        "c_registry_std": cv_res["c_registry_std"],
        "c_trial": None,
        "official_score": None,
        "stress": stress_summary,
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
        "backend": backend_name,
        "alpha": args.alpha,
        "feature_set": feature_set_label,
        "use_schema_preprocessor": bool(args.use_schema_preprocessor),
        "n_features": len(feature_cols),
        "split_id": active_artifact["split_id"],
        "stratification": active_artifact.get("stratification"),
        "metric_id": cv_res["metric_id"],
        "c_registry": round(cv_res["c_registry_mean"], 6),
        "c_registry_std": round(cv_res["c_registry_std"], 6),
        "stress_mean_c": (
            round(stress_summary["mean_stress_c"], 6)
            if stress_summary.get("mean_stress_c") is not None
            else None
        ),
        "stress_worst_drop": (
            round(stress_summary["worst_drop"], 6)
            if stress_summary.get("worst_drop") is not None
            else None
        ),
        "c_trial": None,
        "official_score": None,
        "runtime_sec": round(elapsed_total, 4),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
