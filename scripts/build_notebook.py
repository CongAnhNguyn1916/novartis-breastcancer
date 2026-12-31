import ast
import json
from pathlib import Path
from typing import List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INLINE_MODULES = (
    "kaggle_manager/runtime_checker.py",
    "kaggle_manager/submission_validator.py",
    "src/data/contracts.py",
    "src/features/schema.py",
    "src/features/longitudinal.py",
    "src/features/prior_therapy.py",
    "src/features/interactions.py",
    "src/features/pipeline.py",
    "src/features/clinical_views.py",
    "src/ensemble/blender.py",
    "src/validation/metrics.py",
    "src/models/cox_ridge.py",
    "src/models/xgb_cox.py",
    "src/models/xgb_aft.py",
    "src/models/survival_forest.py",
    "src/models/smooth_cindex.py",
    "src/models/lgbm_cox.py",
    "src/models/catboost_cox.py",
    "src/models/domain_shift.py",
    "src/models/registry.py",
    "src/models/trial.py",
    "src/models/external_transfer.py",
    "src/models/v5_experts.py",
    "src/models/router.py",
)


def _strip_internal_imports(source: str) -> str:
    tree = ast.parse(source)
    lines = source.splitlines()
    drop_ranges = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0 or mod.startswith(("src", "kaggle_manager")):
                drop_ranges.append((node.lineno - 1, node.end_lineno))
        elif isinstance(node, ast.Import):
            if any(alias.name.startswith(("src", "kaggle_manager")) for alias in node.names):
                drop_ranges.append((node.lineno - 1, node.end_lineno))

    drop_lines = set()
    for start, end in drop_ranges:
        for i in range(start, end):
            drop_lines.add(i)

    kept = [line for idx, line in enumerate(lines) if idx not in drop_lines]
    return "\n".join(kept).strip() + "\n"


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def build_notebook(output_path: Path) -> Path:
    schema_path = PROJECT_ROOT / "configs" / "feature_schema.yaml"
    schema_dict = yaml.safe_load(schema_path.read_text(encoding="utf-8")) or {}
    schema_json_literal = json.dumps(schema_dict, sort_keys=True)

    cells: List[dict] = [
        _md_cell(
            chr(35) + " Novartis Breast Cancer — V5 Multi-View & Domain-Aligned Offline CPU Inference\n\n"
            "Self-contained V5 multi-view oncology survival training, transductive STUDYTYPE=1 covariate-shift alignment, and submission validation."
        ),
        _code_cell(
            "import json\n"
            "import os\n"
            "import platform\n"
            "import sys\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import scipy\n"
            "import sklearn\n\n"
            "for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):\n"
            "    os.environ[_var] = os.environ.get(_var, '2')\n\n"
            "INLINE_FEATURE_SCHEMA = json.loads(" + repr(schema_json_literal) + ")\n\n"
            "def resolve_config_path(filename='feature_schema.yaml'):\n"
            "    return Path(filename)\n\n"
            "def _find_data_dir():\n"
            "    env_dir = os.environ.get('NOVARTIS_DATA_DIR', '').strip()\n"
            "    if env_dir:\n"
            "        return Path(env_dir).resolve()\n"
            "    def _has_core_files(p):\n"
            "        return (p / 'train.csv').is_file() and (p / 'test.csv').is_file() and (p / 'sample_submission.csv').is_file()\n"
            "    for canonical in (Path('/kaggle/input/novartis-breastcancer'), Path('/kaggle/input/competitions/novartis-breastcancer')):\n"
            "        if canonical.is_dir() and _has_core_files(canonical):\n"
            "            return canonical.resolve()\n"
            "    kaggle_input = Path('/kaggle/input')\n"
            "    if kaggle_input.is_dir():\n"
            "        matches = sorted({p.parent.resolve() for p in kaggle_input.rglob('train.csv') if _has_core_files(p.parent)})\n"
            "        if matches:\n"
            "            preferred = [m for m in matches if 'novartis' in str(m).lower()]\n"
            "            return preferred[0] if preferred else matches[0]\n"
            "    for candidate in (Path.cwd(), Path.cwd().parent):\n"
            "        if _has_core_files(candidate):\n"
            "            return candidate.resolve()\n"
            "    raise FileNotFoundError('Set NOVARTIS_DATA_DIR to the extracted competition directory')\n\n"
            "DATA_DIR = _find_data_dir()\n"
            "def _find_external_prior_csv():\n"
            "    env_csv = os.environ.get('NOVARTIS_EXTERNAL_PRIOR_CSV', '').strip()\n"
            "    if env_csv.lower() == 'none':\n"
            "        return None\n"
            "    if env_csv:\n"
            "        p = Path(env_csv).resolve()\n"
            "        return p if p.is_file() else None\n"
            "    kaggle_input = Path('/kaggle/input')\n"
            "    if kaggle_input.is_dir():\n"
            "        found = sorted({p.resolve() for p in kaggle_input.rglob('standardized_external_brca.csv')})\n"
            "        if found:\n"
            "            return found[0]\n"
            "    local_cand = DATA_DIR / 'kaggle_dataset_upload' / 'standardized_external_brca.csv'\n"
            "    if local_cand.is_file():\n"
            "        return local_cand.resolve()\n"
            "    return None\n\n"
            "EXTERNAL_PRIOR_CSV = _find_external_prior_csv()\n"
            "default_out = Path('/kaggle/working/submission.csv') if Path('/kaggle/working').is_dir() else (Path.cwd() / 'submission.csv')\n"
            "OUTPUT_PATH = Path(os.environ.get('NOVARTIS_SUBMISSION_PATH', str(default_out)))\n"
            "ROUTER_MODE = os.environ.get('NOVARTIS_ROUTER_MODE', 'routed')\n"
            "RUN_CV_DIAG = os.environ.get('NOVARTIS_RUN_CV_DIAG', '1') == '1'\n"
            "SELECTED_BLOCKS = ('main', 'vs', 'ecog', 'ecg', 'qs', 'prior')\n"
            "SELECTED_AUX_TABLES = ('ECOG.csv', 'PriorMED.csv', 'PriorRAD.csv', 'PriorSUR.csv')\n"
            "DROP_AE_BLOCK = False\n"
            "RANDOM_SEED = 17\n"
            "print({'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'data_dir': str(DATA_DIR), 'router_mode': ROUTER_MODE, 'run_cv_diag': RUN_CV_DIAG, 'pipeline_version': 'V5', 'standalone': True})\n"
        ),
    ]

    for rel_path in INLINE_MODULES:
        src_text = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
        cleaned = _strip_internal_imports(src_text)
        if rel_path == "src/features/schema.py":
            cleaned += (
                "\ndef load_feature_schema(path=None):\n"
                "    return dict(INLINE_FEATURE_SCHEMA)\n"
            )
            cleaned = cleaned.replace(
                "def load_feature_schema(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:",
                "def _unused_load_feature_schema_from_disk(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:",
            )
        cells.append(_code_cell(cleaned))

    cells.extend(
        [
            _code_cell(
                "timer = RuntimeChecker(target_hours=7.0, max_hours=9.0)\n"
                "timer.start('offline_pipeline')\n\n"
                "with timer.track('load_and_validate_contracts'):\n"
                "    train_raw = pd.read_csv(DATA_DIR / 'train.csv')\n"
                "    test_raw = pd.read_csv(DATA_DIR / 'test.csv')\n"
                "    sample_path = DATA_DIR / 'sample_submission.csv'\n"
                "    main_rep = validate_main_tables(train_raw, test_raw)\n"
                "    if not main_rep.is_valid:\n"
                "        raise ValueError(f'main table contract failed: {main_rep.errors}')\n"
                "    train_aux_rep = validate_aux_directory(DATA_DIR / 'train', expected_tables=SELECTED_AUX_TABLES, valid_ids=train_raw['USUBJID'])\n"
                "    if not train_aux_rep.is_valid:\n"
                "        raise ValueError(f'train aux contract failed: {train_aux_rep.errors}')\n"
                "    test_aux_dir = DATA_DIR / 'test'\n"
                "    test_aux_warnings = []\n"
                "    if test_aux_dir.is_dir():\n"
                "        test_aux_rep = validate_aux_directory(test_aux_dir, expected_tables=SELECTED_AUX_TABLES, valid_ids=test_raw['USUBJID'])\n"
                "        if not test_aux_rep.is_valid:\n"
                "            test_aux_warnings = list(test_aux_rep.errors)\n"
                "            print({'test_aux_warnings': test_aux_warnings})\n"
                "print({'train_rows': len(train_raw), 'test_rows': len(test_raw), 'contracts_ok': True, 'test_aux_warning_count': len(test_aux_warnings)})\n"
            ),
            _code_cell(
                "with timer.track('build_features'):\n"
                "    train_df, train_cols, _ = build_v2_feature_matrix(\n"
                "        main_df=train_raw,\n"
                "        aux_dir=DATA_DIR / 'train',\n"
                "        blocks=SELECTED_BLOCKS,\n"
                "        include_process=False,\n"
                "        drop_ae_block=DROP_AE_BLOCK,\n"
                "    )\n"
                "    test_df, test_cols, _ = build_v2_feature_matrix(\n"
                "        main_df=test_raw,\n"
                "        aux_dir=DATA_DIR / 'test' if (DATA_DIR / 'test').is_dir() else None,\n"
                "        blocks=SELECTED_BLOCKS,\n"
                "        include_process=False,\n"
                "        drop_ae_block=DROP_AE_BLOCK,\n"
                "    )\n"
                "    feature_cols = list(train_cols)\n"
                "    feat_rep = validate_feature_columns(feature_cols)\n"
                "    if not feat_rep.is_valid:\n"
                "        raise ValueError(f'feature contract failed: {feat_rep.errors}')\n"
                "    missing_in_test = [c for c in feature_cols if c not in set(test_cols)]\n"
                "print({'n_features': len(feature_cols), 'n_missing_in_test_filled_nan': len(missing_in_test)})\n"
            ),
            _code_cell(
                "with timer.track('cv_diagnostic'):\n"
                "    EXTERNAL_PRIOR = None\n"
                "    if EXTERNAL_PRIOR_CSV is not None and EXTERNAL_PRIOR_CSV.is_file():\n"
                "        ext_table = pd.read_csv(EXTERNAL_PRIOR_CSV)\n"
                "        EXTERNAL_PRIOR = ExternalPrognosticPrior(l2=5.0, random_state=RANDOM_SEED).fit_from_harmonized_table(ext_table)\n"
                "        print({'external_prior_csv': str(EXTERNAL_PRIOR_CSV), 'external_prior': EXTERNAL_PRIOR.summary()})\n"
                "    else:\n"
                "        print({'external_prior_csv': None, 'external_prior': {'fitted': False}})\n"
                "    y_time = train_df['PROGRESSDAY'].to_numpy(dtype=np.float64)\n"
                "    y_event = train_df['PROGRESS'].to_numpy(dtype=np.int64)\n"
                "    X_train = train_df.loc[:, feature_cols]\n"
                "    if RUN_CV_DIAG and len(train_raw) >= 40:\n"
                "        from sklearn.model_selection import StratifiedKFold\n"
                "        strat_labels = y_event.copy()\n"
                "        try:\n"
                "            candidate = np.full(len(y_event), -1, dtype=np.int64)\n"
                "            feasible = True\n"
                "            for ev_val in (0, 1):\n"
                "                ev_mask = y_event == ev_val\n"
                "                if int(np.sum(ev_mask)) < 5:\n"
                "                    feasible = False\n"
                "                    break\n"
                "                bins = pd.qcut(y_time[ev_mask], q=4, labels=False, duplicates='drop')\n"
                "                candidate[ev_mask] = ev_val * 10 + np.asarray(bins, dtype=np.int64)\n"
                "            if feasible:\n"
                "                _, counts = np.unique(candidate, return_counts=True)\n"
                "                if np.all(counts >= 5):\n"
                "                    strat_labels = candidate\n"
                "        except Exception:\n"
                "            strat_labels = y_event.copy()\n"
                "        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)\n"
                "        reg_scores = []\n"
                "        rob_scores = []\n"
                "        reg_backends = set()\n"
                "        rob_backends = set()\n"
                "        for tr_idx, va_idx in skf.split(X_train, strat_labels):\n"
                "            m_reg = V5RegistryExpertModel(random_state=RANDOM_SEED, use_schema_preprocessor=True, external_prior=EXTERNAL_PRIOR)\n"
                "            m_reg.fit(X_train.iloc[tr_idx], y_time[tr_idx], y_event[tr_idx])\n"
                "            reg_scores.append(float(harrell_c_index(y_time[va_idx], y_event[va_idx], m_reg.predict(X_train.iloc[va_idx]))))\n"
                "            reg_backends.add(m_reg.backend_)\n"
                "            m_rob = V5TrialExpertModel(random_state=RANDOM_SEED, use_schema_preprocessor=True, external_prior=EXTERNAL_PRIOR)\n"
                "            m_rob.fit(X_train.iloc[tr_idx], y_time[tr_idx], y_event[tr_idx])\n"
                "            rob_scores.append(float(harrell_c_index(y_time[va_idx], y_event[va_idx], m_rob.predict(X_train.iloc[va_idx]))))\n"
                "            rob_backends.add(m_rob.backend_)\n"
                "        cv_diag = {\n"
                "            'cv_seed': RANDOM_SEED,\n"
                "            'n_folds': 5,\n"
                "            'registry_cv_mean': round(float(np.mean(reg_scores)), 6),\n"
                "            'registry_cv_std': round(float(np.std(reg_scores, ddof=0)), 6),\n"
                "            'robust_cv_mean': round(float(np.mean(rob_scores)), 6),\n"
                "            'robust_cv_std': round(float(np.std(rob_scores, ddof=0)), 6),\n"
                "            'registry_backend': sorted(reg_backends),\n"
                "            'robust_backend': sorted(rob_backends),\n"
                "        }\n"
                "        print(cv_diag)\n"
                "    else:\n"
                "        cv_diag = {'skipped': True, 'train_rows': len(train_raw)}\n"
                "        print(cv_diag)\n"
            ),
            _code_cell(
                "with timer.track('fit_experts'):\n"
                "    X_test_aligned = test_df.reindex(columns=feature_cols)\n"
                "    test_domains = test_df['STUDYTYPE'].to_numpy()\n"
                "    trial_mask = test_domains == 1\n"
                "    X_test_trial = X_test_aligned.iloc[np.flatnonzero(trial_mask)] if np.any(trial_mask) else None\n"
                "    registry_expert = V5RegistryExpertModel(random_state=RANDOM_SEED, use_schema_preprocessor=True, external_prior=EXTERNAL_PRIOR)\n"
                "    registry_expert.fit(X_train, y_time, y_event)\n"
                "    robust_expert = V5TrialExpertModel(random_state=RANDOM_SEED, use_schema_preprocessor=True, external_prior=EXTERNAL_PRIOR)\n"
                "    robust_expert.fit(X_train, y_time, y_event, X_target_domain=X_test_trial)\n"
                "    router = DomainRouter(\n"
                "        registry_expert=registry_expert,\n"
                "        trial_expert=robust_expert,\n"
                "        mode=ROUTER_MODE,\n"
                "        domain_col='STUDYTYPE',\n"
                "    )\n"
                "print({'registry_backend': registry_expert.backend_, 'robust_backend': robust_expert.backend_, 'trial_shift_diagnostics': robust_expert.shift_diagnostics_, 'dropped_shift_cols': robust_expert.dropped_shift_cols_, 'router_mode': ROUTER_MODE})\n"
            ),
            _code_cell(
                "with timer.track('predict_and_validate'):\n"
                "    preds = router.predict(X_test_aligned, domains=test_domains)\n"
                "    sub_df = pd.DataFrame({'USUBJID': test_df['USUBJID'].astype(str), 'prediction': preds})\n"
                "    sample_ids = pd.read_csv(sample_path)['USUBJID'].astype(str)\n"
                "    sub_df = sub_df.set_index('USUBJID').reindex(sample_ids).reset_index()\n"
                "    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)\n"
                "    sub_df.to_csv(OUTPUT_PATH, index=False)\n"
                "    validation = validate_submission(OUTPUT_PATH, sample_path, check_order=True)\n"
                "    if not validation.is_valid:\n"
                "        raise ValueError(f'submission validation failed: {validation.errors}')\n"
                "final_runtime = timer.checkpoint('total_offline_pipeline')\n"
                "print({'submission_valid': validation.is_valid, 'row_count': validation.row_count, 'output_path': str(OUTPUT_PATH), 'runtime_status': final_runtime.status, 'elapsed_seconds': round(final_runtime.elapsed_seconds, 4)})\n"
            ),
        ]
    )

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return output_path


def main() -> int:
    out = PROJECT_ROOT / "notebooks" / "Novartis.ipynb"
    build_notebook(out)
    print(f"Generated standalone notebook: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
