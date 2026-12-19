import numpy as np
import pandas as pd


def engine_feature_frame(frame: pd.DataFrame, sensor_columns: list[str]) -> pd.DataFrame:
    frames = []
    setting_columns = [c for c in frame.columns if c.startswith("setting_")]
    for unit, engine in frame.groupby("unit_number", sort=True):
        engine = engine.sort_values("cycle")
        features = {"unit_number": int(unit), "last_cycle": int(engine["cycle"].iloc[-1])}
        for column in setting_columns:
            features[f"{column}_last"] = float(engine[column].iloc[-1])
        for column in sensor_columns:
            values = engine[column].to_numpy()
            features[f"{column}_last"] = float(values[-1])
            features[f"{column}_mean"] = float(np.mean(values))
            features[f"{column}_std"] = float(np.std(values))
            features[f"{column}_slope"] = float(np.polyfit(np.arange(len(values)), values, 1)[0])
        frames.append(features)
    return pd.DataFrame(frames)


def create_lstm_sequences(
    frame: pd.DataFrame,
    sensor_columns: list[str],
    sequence_length: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    sequences, labels = [], []
    for _, engine in frame.groupby("unit_number"):
        engine = engine.sort_values("cycle")
        values = engine[sensor_columns].to_numpy(dtype=np.float32)
        rul = engine["RUL"].to_numpy(dtype=np.float32)
        if len(engine) < sequence_length:
            continue
        for end in range(sequence_length - 1, len(engine)):
            sequences.append(values[end - sequence_length + 1:end + 1])
            labels.append(rul[end])
    if not sequences:
        return np.empty((0, sequence_length, len(sensor_columns))), np.empty((0,))
    return np.asarray(sequences), np.asarray(labels)


def row_feature_frame(frame: pd.DataFrame, sensor_columns: list[str]) -> pd.DataFrame:
    frames = []
    setting_columns = [c for c in frame.columns if c.startswith("setting_")]
    for unit, engine in frame.groupby("unit_number", sort=True):
        engine = engine.sort_values("cycle").copy()
        for index, row in engine.iterrows():
            features = {
                "unit_number": int(unit),
                "cycle": int(row["cycle"]),
            }
            history = engine[engine["cycle"] <= row["cycle"]]
            for column in setting_columns:
                features[f"{column}_last"] = float(row[column])
            for column in sensor_columns:
                values = history[column].to_numpy(dtype=float)
                features[f"{column}_last"] = float(row[column])
                features[f"{column}_mean"] = float(np.mean(values))
                features[f"{column}_std"] = float(np.std(values))
                features[f"{column}_slope"] = float(
                    np.polyfit(np.arange(len(values)), values, 1)[0] if len(values) > 1 else 0.0
                )
            frames.append(features)
    return pd.DataFrame(frames)
