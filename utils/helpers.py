from pathlib import Path
import pandas as pd


def read_nasa_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    frame = frame.dropna(axis=1, how="all")
    return frame


def format_dataset_name(dataset: str) -> str:
    return dataset.upper()
