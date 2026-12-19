from typing import Iterable
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def add_training_rul(frame: pd.DataFrame, clip: int | None = 125) -> pd.DataFrame:
    result = frame.copy()
    max_cycle = result.groupby("unit_number")["cycle"].transform("max")
    result["RUL"] = max_cycle - result["cycle"]
    if clip is not None:
        result["RUL"] = result["RUL"].clip(upper=clip)
    return result


def remove_constant_sensors(frame: pd.DataFrame) -> list[str]:
    sensor_columns = [column for column in frame.columns if column.startswith("sensor_")]
    return [column for column in sensor_columns if frame[column].nunique(dropna=True) > 1]


def fit_scaler(train_frame: pd.DataFrame, sensor_columns: Iterable[str]) -> tuple[StandardScaler, list[str]]:
    columns = list(sensor_columns)
    scaler = StandardScaler()
    scaler.fit(train_frame[columns])
    return scaler, columns


def transform_sensors(frame: pd.DataFrame, scaler: StandardScaler, columns: Iterable[str]) -> pd.DataFrame:
    result = frame.copy()
    columns = list(columns)
    result[columns] = scaler.transform(result[columns])
    return result
