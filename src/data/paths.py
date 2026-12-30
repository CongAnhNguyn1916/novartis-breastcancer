import hashlib
import os
from pathlib import Path
from typing import Optional, Union


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_DATA_FILES = ("train.csv", "test.csv", "sample_submission.csv")


def resolve_data_dir(data_dir: Optional[Union[str, Path]] = None) -> Path:
    if data_dir is not None and str(data_dir).strip() != "":
        return Path(data_dir).expanduser().resolve()
    env_dir = os.environ.get("NOVARTIS_DATA_DIR")
    if env_dir is not None and env_dir.strip() != "":
        return Path(env_dir).expanduser().resolve()
    return PROJECT_ROOT.parent.resolve()


def has_competition_data(data_dir: Optional[Union[str, Path]] = None) -> bool:
    root = resolve_data_dir(data_dir)
    if not root.exists():
        return False
    return all((root / filename).is_file() for filename in REQUIRED_DATA_FILES)


def resolve_config_path(filename: str = "competition.yaml") -> Path:
    return (PROJECT_ROOT / "configs" / filename).resolve()


def resolve_external_pack_dir(path: Optional[Union[str, Path]] = None) -> Path:
    if path is not None and str(path).strip() != "":
        return Path(path).expanduser().resolve()
    env_dir = os.environ.get("NOVARTIS_EXTERNAL_DIR")
    if env_dir is not None and env_dir.strip() != "":
        return Path(env_dir).expanduser().resolve()
    return (resolve_data_dir() / "external_data_pack").resolve()


def compute_file_sha256(path: Union[str, Path], chunk_size: int = 65536) -> str:
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def compute_dataset_hash(data_dir: Union[str, Path]) -> str:
    root = Path(data_dir).resolve()
    train_csv = root / "train.csv"
    if not train_csv.is_file():
        raise FileNotFoundError(f"train.csv not found in {root}")
    digest = hashlib.sha256()
    digest.update(f"train.csv:{compute_file_sha256(train_csv)}\n".encode("utf-8"))
    aux_dir = root / "train"
    if aux_dir.is_dir():
        for csv_path in sorted(aux_dir.glob("*.csv"), key=lambda p: p.name):
            if csv_path.is_file():
                rel = f"train/{csv_path.name}"
                digest.update(f"{rel}:{compute_file_sha256(csv_path)}\n".encode("utf-8"))
    return digest.hexdigest()
