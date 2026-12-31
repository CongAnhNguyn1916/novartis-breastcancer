import json
import os
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

from kaggle_manager.submission_validator import validate_submission
from scripts.build_notebook import build_notebook
from src.data.paths import has_competition_data, resolve_data_dir
from src.models.xgb_aft import XGBAFTModel
from src.models.xgb_cox import XGBCoxModel


def _exec_notebook_standalone(nb_path: Path, env_vars: dict, block_root: Path) -> dict:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    saved_env = {k: os.environ.get(k) for k in env_vars}
    saved_path = list(sys.path)
    saved_mods = {}
    for mod_name in list(sys.modules.keys()):
        if mod_name == "src" or mod_name.startswith("src.") or mod_name == "kaggle_manager" or mod_name.startswith("kaggle_manager."):
            saved_mods[mod_name] = sys.modules[mod_name]
            sys.modules[mod_name] = None

    block_resolved = str(block_root.resolve())
    sys.path = [p for p in sys.path if str(Path(p or ".").resolve()) != block_resolved]
    os.environ.update({k: str(v) for k, v in env_vars.items()})
    namespace = {}
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                exec(compile(source, f"{nb_path.name}", "exec"), namespace)
        return namespace
    finally:
        sys.path = saved_path
        for mod_name in list(sys.modules.keys()):
            if sys.modules.get(mod_name) is None and mod_name in saved_mods:
                sys.modules[mod_name] = saved_mods[mod_name]
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _write_synthetic_dataset(root: Path, n_train: int = 80, n_test: int = 1000) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    train_ids = [f"TR_{i:04d}" for i in range(n_train)]
    test_ids = [f"SYN_{i:04d}" for i in range(n_test)]

    train_df = pd.DataFrame(
        {
            "USUBJID": train_ids,
            "STUDYTYPE": 2,
            "ETHNIC": rng.choice([1, 2, 97], size=n_train),
            "AGEGROUP": rng.choice([1, 2, 3, 4], size=n_train),
            "HISTGRAD": rng.choice([1, 2, 3, 99], size=n_train),
            "PROGRESS": rng.integers(0, 2, size=n_train),
            "PROGRESSDAY": rng.uniform(110.0, 800.0, size=n_train),
        }
    )
    test_df = pd.DataFrame(
        {
            "USUBJID": test_ids,
            "STUDYTYPE": rng.choice([1, 2], size=n_test),
            "ETHNIC": rng.choice([1, 2, 97, 98], size=n_test),
            "AGEGROUP": rng.choice([1, 2, 3, 4], size=n_test),
            "HISTGRAD": rng.choice([1, 2, 3, 99], size=n_test),
        }
    )
    test_df = test_df.sample(frac=1.0, random_state=43).reset_index(drop=True)

    train_df.to_csv(root / "train.csv", index=False)
    test_df.to_csv(root / "test.csv", index=False)
    pd.DataFrame({"USUBJID": test_ids, "prediction": 0.0}).to_csv(
        root / "sample_submission.csv", index=False
    )

    for split_name, ids in (("train", train_ids), ("test", test_ids)):
        aux_dir = root / split_name
        aux_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "USUBJID": ids[: max(1, len(ids) // 2)],
                "ECOGDAY": 10.0,
                "ECOG": rng.choice([0, 1, 2], size=max(1, len(ids) // 2)),
            }
        ).to_csv(aux_dir / "ECOG.csv", index=False)
        pd.DataFrame(
            {
                "USUBJID": ids[: max(1, len(ids) // 2)],
                "PTMEDNAM": 1,
                "PTMEDSTARTDAY": -300.0,
                "PTMEDENDDAY": -200.0,
                "PTMEDSET": 1.0,
                "PTMEDBRESP": 2.0,
                "PTMEDREAS": 1.0,
            }
        ).to_csv(aux_dir / "PriorMED.csv", index=False)
        pd.DataFrame(
            columns=["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"]
        ).to_csv(aux_dir / "PriorRAD.csv", index=False)
        pd.DataFrame(columns=["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"]).to_csv(
            aux_dir / "PriorSUR.csv", index=False
        )
        pd.DataFrame(
            columns=[
                "USUBJID",
                "ECGDAY",
                "QTCFTIME",
                "QTINTERV",
                "QTINTERCAT",
                "QRSINTERV",
                "PRINTERV",
                "RRINTERV",
                "EGHEARTRAT",
            ]
        ).to_csv(aux_dir / "ECG.csv", index=False)
        pd.DataFrame(columns=["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"]).to_csv(
            aux_dir / "QS1.csv", index=False
        )
        pd.DataFrame(columns=["USUBJID", "QSDAY", "SCORE4", "SCORE5"]).to_csv(
            aux_dir / "QS2.csv", index=False
        )
        pd.DataFrame(
            columns=["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"]
        ).to_csv(aux_dir / "VS.csv", index=False)


def test_notebook_determinism_standalone_on_1000_patients(tmp_path):
    data_root = tmp_path / "syn_data"
    _write_synthetic_dataset(data_root, n_train=80, n_test=1000)

    nb_path = tmp_path / "Novartis.ipynb"
    build_notebook(nb_path)
    sub1 = tmp_path / "sub_run1.csv"
    sub2 = tmp_path / "sub_run2.csv"

    project_root = Path(__file__).resolve().parents[1]
    for out_path in (sub1, sub2):
        _exec_notebook_standalone(
            nb_path,
            {
                "NOVARTIS_DATA_DIR": data_root,
                "NOVARTIS_SUBMISSION_PATH": out_path,
                "NOVARTIS_ROUTER_MODE": "routed",
                "NOVARTIS_RUN_CV_DIAG": "0",
            },
            block_root=project_root,
        )

    df1 = pd.read_csv(sub1)
    df2 = pd.read_csv(sub2)
    pd.testing.assert_frame_equal(df1, df2)
    val = validate_submission(sub1, data_root / "sample_submission.csv", check_order=True)
    assert val.is_valid is True
    assert val.row_count == 1000


def test_notebook_standalone_cv_diagnostic_on_synthetic(tmp_path):
    data_root = tmp_path / "syn_cv"
    _write_synthetic_dataset(data_root, n_train=60, n_test=20)
    nb_path = tmp_path / "Novartis.ipynb"
    build_notebook(nb_path)
    out_path = tmp_path / "syn_cv_sub.csv"
    project_root = Path(__file__).resolve().parents[1]
    ns = _exec_notebook_standalone(
        nb_path,
        {
            "NOVARTIS_DATA_DIR": data_root,
            "NOVARTIS_SUBMISSION_PATH": out_path,
            "NOVARTIS_ROUTER_MODE": "routed",
            "NOVARTIS_RUN_CV_DIAG": "1",
        },
        block_root=project_root,
    )
    assert ns["cv_diag"]["n_folds"] == 5
    assert 0.0 <= ns["cv_diag"]["registry_cv_mean"] <= 1.0
    assert 0.0 <= ns["cv_diag"]["robust_cv_mean"] <= 1.0
    val = validate_submission(out_path, data_root / "sample_submission.csv", check_order=True)
    assert val.is_valid is True


def test_notebook_real_data_standalone_integration(tmp_path):
    data_dir = resolve_data_dir()
    if not has_competition_data(data_dir):
        pytest.skip("competition data not available")
    project_root = Path(__file__).resolve().parents[1]
    nb_path = project_root / "notebooks" / "Novartis.ipynb"
    if not nb_path.is_file():
        build_notebook(nb_path)
    isolated_nb = tmp_path / "Novartis.ipynb"
    isolated_nb.write_text(nb_path.read_text(encoding="utf-8"), encoding="utf-8")
    out_path = tmp_path / "real_nb_submission.csv"
    ns = _exec_notebook_standalone(
        isolated_nb,
        {
            "NOVARTIS_DATA_DIR": data_dir,
            "NOVARTIS_SUBMISSION_PATH": out_path,
            "NOVARTIS_ROUTER_MODE": "routed",
            "NOVARTIS_RUN_CV_DIAG": "1",
        },
        block_root=project_root,
    )
    assert ns["cv_diag"]["n_folds"] == 5
    assert 0.0 <= ns["cv_diag"]["registry_cv_mean"] <= 1.0
    val = validate_submission(out_path, data_dir / "sample_submission.csv", check_order=True)
    assert val.is_valid is True


def test_mocked_native_xgboost_output_margin_and_zero_features(monkeypatch):
    calls = {"cox_margin": [], "aft_margin": [], "dtypes": []}

    class _FakeDMatrix:
        def __init__(self, data):
            self.data = np.asarray(data)
            self.info = {}

        def set_float_info(self, key, values):
            arr = np.asarray(values)
            calls["dtypes"].append((key, str(arr.dtype)))
            self.info[key] = arr

    class _FakeXGBRegressor:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y, eval_set=None, sample_weight=None, verbose=False):
            return self

        def predict(self, X, output_margin=False):
            calls["cox_margin"].append(bool(output_margin))
            return np.full(len(X), 0.25 if output_margin else 1e9, dtype=np.float32)

    class _FakeBooster:
        def predict(self, dmatrix, output_margin=False):
            calls["aft_margin"].append(bool(output_margin))
            return np.full(len(dmatrix.data), 5.0 if output_margin else 100.0, dtype=np.float32)

    fake_xgb = types.ModuleType("xgboost")
    fake_xgb.DMatrix = _FakeDMatrix
    fake_xgb.XGBRegressor = _FakeXGBRegressor
    fake_xgb.train = lambda params, dtrain, num_boost_round=10: _FakeBooster()
    monkeypatch.setitem(sys.modules, "xgboost", fake_xgb)

    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "f2": [0.5, 1.5, 2.5, 3.5]})
    t = np.array([120.0, 240.0, 360.0, 480.0])
    e = np.array([1, 0, 1, 0])

    cox = XGBCoxModel(use_schema_preprocessor=False).fit(X, t, e)
    assert cox.backend_ == "xgboost"
    cox_preds = cox.predict(X)
    assert calls["cox_margin"] == [True]
    assert np.allclose(cox_preds, 0.25)

    aft = XGBAFTModel(use_schema_preprocessor=False).fit(X, t, e)
    assert aft.backend_ == "xgboost"
    aft_preds = aft.predict(X)
    assert calls["aft_margin"] == [True]
    assert ("label_lower_bound", "float32") in calls["dtypes"]
    assert ("label_upper_bound", "float32") in calls["dtypes"]
    assert np.allclose(aft_preds, -5.0)

    X_empty = pd.DataFrame(index=range(4))
    cox_empty = XGBCoxModel(use_schema_preprocessor=False).fit(X_empty, t, e)
    assert cox_empty.backend_ == "xgboost"
    assert np.allclose(cox_empty.predict(X_empty), 0.0)

    aft_empty = XGBAFTModel(use_schema_preprocessor=False).fit(X_empty, t, e)
    assert aft_empty.backend_ == "xgboost"
    assert np.allclose(aft_empty.predict(X_empty), 0.0)
