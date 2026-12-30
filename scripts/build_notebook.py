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
    "src/ensemble/blender.py",
    "src/models/cox_ridge.py",
    "src/models/xgb_cox.py",
    "src/models/xgb_aft.py",
    "src/models/survival_forest.py",
    "src/models/registry.py",
    "src/models/trial.py",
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
            chr(35) + " Novartis Breast Cancer — Standalone Offline CPU Inference\n\n"
            "Self-contained survival training, domain-routed rank inference, and submission schema validation."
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
            "    kaggle_input = Path('/kaggle/input')\n"
            "    if kaggle_input.is_dir():\n"
            "        matches = [p.parent for p in kaggle_input.rglob('train.csv') if (p.parent / 'sample_submission.csv').is_file()]\n"
            "        if len(matches) == 1:\n"
            "            return matches[0].resolve()\n"
            "    for candidate in (Path.cwd(), Path.cwd().parent):\n"
            "        if (candidate / 'train.csv').is_file() and (candidate / 'sample_submission.csv').is_file():\n"
            "            return candidate.resolve()\n"
            "    raise FileNotFoundError('Set NOVARTIS_DATA_DIR to the extracted competition directory')\n\n"
            "DATA_DIR = _find_data_dir()\n"
            "default_out = Path('/kaggle/working/submission.csv') if Path('/kaggle/working').is_dir() else (Path.cwd() / 'submission.csv')\n"
            "OUTPUT_PATH = Path(os.environ.get('NOVARTIS_SUBMISSION_PATH', str(default_out)))\n"
            "ROUTER_MODE = os.environ.get('NOVARTIS_ROUTER_MODE', 'routed')\n"
            "SELECTED_BLOCKS = ('main', 'ecog', 'prior')\n"
            "DROP_AE_BLOCK = True\n"
            "RANDOM_SEED = 17\n"
            "print({'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'router_mode': ROUTER_MODE, 'standalone': True})\n"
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
                "    train_aux_rep = validate_aux_directory(DATA_DIR / 'train', valid_ids=train_raw['USUBJID'])\n"
                "    if not train_aux_rep.is_valid:\n"
                "        raise ValueError(f'train aux contract failed: {train_aux_rep.errors}')\n"
                "    test_aux_dir = DATA_DIR / 'test'\n"
                "    if test_aux_dir.is_dir():\n"
                "        test_aux_rep = validate_aux_directory(test_aux_dir, valid_ids=test_raw['USUBJID'])\n"
                "        if not test_aux_rep.is_valid:\n"
                "            raise ValueError(f'test aux contract failed: {test_aux_rep.errors}')\n"
                "print({'train_rows': len(train_raw), 'test_rows': len(test_raw), 'contracts_ok': True})\n"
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
                "    shared_cols = [c for c in train_cols if c in set(test_cols)]\n"
                "    feat_rep = validate_feature_columns(shared_cols)\n"
                "    if not feat_rep.is_valid:\n"
                "        raise ValueError(f'feature contract failed: {feat_rep.errors}')\n"
                "print({'n_shared_features': len(shared_cols)})\n"
            ),
            _code_cell(
                "with timer.track('fit_experts'):\n"
                "    y_time = train_df['PROGRESSDAY'].to_numpy(dtype=np.float64)\n"
                "    y_event = train_df['PROGRESS'].to_numpy(dtype=np.int64)\n"
                "    X_train = train_df.loc[:, shared_cols]\n"
                "    registry_expert = RegistryExpertModel(random_state=RANDOM_SEED, use_schema_preprocessor=True)\n"
                "    registry_expert.fit(X_train, y_time, y_event)\n"
                "    robust_expert = RobustExpertModel(random_state=RANDOM_SEED, use_schema_preprocessor=True)\n"
                "    robust_expert.fit(X_train, y_time, y_event)\n"
                "    router = DomainRouter(\n"
                "        registry_expert=registry_expert,\n"
                "        trial_expert=robust_expert,\n"
                "        mode=ROUTER_MODE,\n"
                "        domain_col='STUDYTYPE',\n"
                "    )\n"
                "print({'registry_backend': registry_expert.backend_, 'robust_backend': robust_expert.backend_, 'router_mode': ROUTER_MODE})\n"
            ),
            _code_cell(
                "with timer.track('predict_and_validate'):\n"
                "    X_test = test_df.loc[:, shared_cols]\n"
                "    preds = router.predict(X_test, domains=test_df['STUDYTYPE'].to_numpy())\n"
                "    sub_df = pd.DataFrame({'USUBJID': test_df['USUBJID'].astype(str), 'prediction': preds})\n"
                "    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)\n"
                "    sub_df.to_csv(OUTPUT_PATH, index=False)\n"
                "    validation = validate_submission(OUTPUT_PATH, sample_path, check_order=False)\n"
                "    if not validation.is_valid:\n"
                "        raise ValueError(f'submission validation failed: {validation.errors}')\n"
                "final_runtime = timer.checkpoint('total_offline_pipeline')\n"
                "print({'submission_valid': validation.is_valid, 'row_count': validation.row_count, 'runtime_status': final_runtime.status, 'elapsed_seconds': round(final_runtime.elapsed_seconds, 4)})\n"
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
