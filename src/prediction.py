from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from src.feature_engineering import row_feature_frame


def load_artifacts(dataset: str, model_dir: Path, scaler_dir: Path) -> dict:
    dataset = dataset.upper()
    model = joblib.load(model_dir / f"{dataset}_best.joblib")
    scaler = joblib.load(scaler_dir / f"{dataset}_scaler.joblib")
    metadata = joblib.load(model_dir / f"{dataset}_metadata.joblib")
    return {"model": model, "scaler": scaler, "metadata": metadata}


def predict_engine_rows(frame: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    metadata = artifacts["metadata"]
    feature_columns = metadata["feature_columns"]
    sensor_columns = metadata["sensor_columns"]
    features = row_feature_frame(frame, sensor_columns)
    features = features.groupby("unit_number", sort=True).tail(1).reset_index(drop=True)
    missing = [column for column in feature_columns if column not in features]
    if missing:
        raise ValueError(f"Prediction upload is missing derived features: {missing[:5]}")
    pred = artifacts["model"].predict(features[feature_columns])
    result = pd.DataFrame({
        "unit_number": features["unit_number"],
        "last_cycle": features["cycle"],
        "Predicted_RUL": np.clip(pred, 0, None),
    })
    return result
