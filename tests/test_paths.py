from src.data.paths import (
    PROJECT_ROOT,
    compute_dataset_hash,
    has_competition_data,
    resolve_config_path,
    resolve_data_dir,
)


def test_resolve_data_dir_explicit_overrides_env(tmp_path, monkeypatch):
    env_dir = tmp_path / "env_data"
    explicit_dir = tmp_path / "explicit_data"
    monkeypatch.setenv("NOVARTIS_DATA_DIR", str(env_dir))
    assert resolve_data_dir(explicit_dir) == explicit_dir.resolve()


def test_resolve_data_dir_env_used_when_no_arg(tmp_path, monkeypatch):
    env_dir = tmp_path / "env_data"
    monkeypatch.setenv("NOVARTIS_DATA_DIR", str(env_dir))
    assert resolve_data_dir() == env_dir.resolve()


def test_resolve_data_dir_default_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.delenv("NOVARTIS_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    assert resolve_data_dir() == PROJECT_ROOT.parent.resolve()
    assert resolve_config_path("competition.yaml").is_file()


def test_has_competition_data_and_hash(tmp_path):
    assert has_competition_data(tmp_path) is False
    (tmp_path / "train.csv").write_text("USUBJID,PROGRESS,PROGRESSDAY\na,1,120\n", encoding="utf-8")
    (tmp_path / "test.csv").write_text("USUBJID\nb\n", encoding="utf-8")
    (tmp_path / "sample_submission.csv").write_text("USUBJID,prediction\nb,0.0\n", encoding="utf-8")
    assert has_competition_data(tmp_path) is True

    h1 = compute_dataset_hash(tmp_path)
    aux_dir = tmp_path / "train"
    aux_dir.mkdir()
    (aux_dir / "VS.csv").write_text("USUBJID,VSTESTDAY\na,10\n", encoding="utf-8")
    h2 = compute_dataset_hash(tmp_path)
    assert h1 != h2
    assert len(h2) == 64
