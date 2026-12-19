from pathlib import Path
import pandas as pd
from utils.config import DATA_DIR
from utils.helpers import read_nasa_file

COLUMNS = (
    ["unit_number", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

EXPECTED_FILES = [
    *(f"{kind}_{dataset}.txt" for dataset in ("FD001", "FD002", "FD003", "FD004")
      for kind in ("train", "test")),
    *(f"RUL_{dataset}.txt" for dataset in ("FD001", "FD002", "FD003", "FD004")),
]


def validate_dataset_files(data_dir: Path = DATA_DIR) -> tuple[bool, list[str]]:
    missing = [name for name in EXPECTED_FILES if not (data_dir / name).is_file()]
    return not missing, missing


def load_dataset(dataset: str, split: str = "train", data_dir: Path = DATA_DIR) -> pd.DataFrame:
    dataset = dataset.upper()
    split = split.lower()
    if dataset not in ("FD001", "FD002", "FD003", "FD004"):
        raise ValueError("Dataset must be FD001, FD002, FD003, or FD004")
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    frame = read_nasa_file(data_dir / f"{split}_{dataset}.txt")
    if frame.shape[1] != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns, found {frame.shape[1]}")
    frame.columns = COLUMNS
    frame = frame.fillna(frame.median(numeric_only=True))
    return frame


def load_rul(dataset: str, data_dir: Path = DATA_DIR) -> pd.Series:
    dataset = dataset.upper()
    frame = read_nasa_file(data_dir / f"RUL_{dataset}.txt")
    return pd.Series(frame.iloc[:, 0].astype(float), name="RUL")
