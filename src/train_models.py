import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from src.data_loader import load_dataset, load_rul
from src.preprocessing import add_training_rul, remove_constant_sensors, fit_scaler, transform_sensors
from src.feature_engineering import engine_feature_frame, create_lstm_sequences, row_feature_frame
from src.evaluation import regression_metrics
from utils.config import MODEL_DIR, SCALER_DIR, RUL_CLIP, REPORT_DIR


def train_all(dataset: str, lightweight: bool = True) -> dict:
    dataset = dataset.upper()
    train = add_training_rul(load_dataset(dataset, "train"), RUL_CLIP)
    test = load_dataset(dataset, "test")
    actual = load_rul(dataset)

    sensor_columns = remove_constant_sensors(train)
    scaler, sensor_columns = fit_scaler(train, sensor_columns)
    joblib.dump(scaler, SCALER_DIR / f"{dataset}_scaler.joblib")

    train_features = row_feature_frame(train, sensor_columns)
    train_features["RUL"] = train_features.apply(
        lambda row: train[
            (train["unit_number"] == row["unit_number"])
            & (train["cycle"] == row["cycle"])
        ]["RUL"].iloc[0],
        axis=1,
    )
    feature_columns = [c for c in train_features.columns if c not in ("unit_number", "last_cycle", "RUL")]

    units = train_features["unit_number"].unique()
    train_units, val_units = train_test_split(units, test_size=0.2, random_state=42)
    train_split = train_features[train_features["unit_number"].isin(train_units)]
    val_split = train_features[train_features["unit_number"].isin(val_units)]
    x_train, y_train = train_split[feature_columns], train_split["RUL"]
    x_val, y_val = val_split[feature_columns], val_split["RUL"]

    results = {}
    rf = RandomForestRegressor(
        n_estimators=80 if lightweight else 300,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(x_train, y_train)
    rf_pred = rf.predict(x_val)
    results["RandomForest"] = {"model": rf, "metrics": regression_metrics(y_val, rf_pred)}

    try:
        from xgboost import XGBRegressor
        xgb = XGBRegressor(
            n_estimators=100 if lightweight else 500,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )
        xgb.fit(x_train, y_train)
        xgb_pred = xgb.predict(x_val)
        results["XGBoost"] = {"model": xgb, "metrics": regression_metrics(y_val, xgb_pred)}
    except Exception as exc:
        results["XGBoost"] = {"error": f"{type(exc).__name__}: {exc}"}

    lstm_error = None
    try:
        from src.lstm_model import build_lstm
        train_scaled = transform_sensors(train, scaler, sensor_columns)
        sequence_length = 30
        x_lstm, y_lstm = create_lstm_sequences(
            add_training_rul(train_scaled, RUL_CLIP), sensor_columns, sequence_length
        )
        if len(x_lstm) > 100:
            split_at = int(len(x_lstm) * 0.8)
            lstm = build_lstm(sequence_length, len(sensor_columns))
            from tensorflow.keras.callbacks import EarlyStopping
            lstm.fit(
                x_lstm[:split_at], y_lstm[:split_at],
                validation_data=(x_lstm[split_at:], y_lstm[split_at:]),
                epochs=12 if lightweight else 50,
                batch_size=128,
                callbacks=[EarlyStopping(patience=3, restore_best_weights=True)],
                verbose=0,
            )
            lstm_pred = lstm.predict(x_lstm[split_at:], verbose=0).reshape(-1)
            results["LSTM"] = {
                "model": lstm,
                "metrics": regression_metrics(y_lstm[split_at:], lstm_pred),
            }
            lstm.save(MODEL_DIR / f"{dataset}_LSTM.keras")
        else:
            lstm_error = "Insufficient sequences for LSTM training"
    except Exception as exc:
        lstm_error = f"{type(exc).__name__}: {exc}"
    if lstm_error:
        results["LSTM"] = {"error": lstm_error}

    usable = [name for name, item in results.items() if "metrics" in item]
    if not usable:
        raise RuntimeError("No model completed training.")
    best_name = min(
        usable,
        key=lambda name: results[name]["metrics"]["RMSE"],
    )
    best_model = results[best_name]["model"]
    joblib.dump(best_model, MODEL_DIR / f"{dataset}_best.joblib")

    test_features = row_feature_frame(test, sensor_columns)
    test_features = test_features.groupby("unit_number", sort=True).tail(1).reset_index(drop=True)
    test_predictions = np.clip(best_model.predict(test_features[feature_columns]), 0, None)
    test_report = pd.DataFrame({
        "Engine_ID": test_features["unit_number"].astype(int),
        "Actual_RUL": actual.to_numpy()[:len(test_features)],
        "Predicted_RUL": test_predictions,
    })
    test_report["Prediction_Error"] = test_report["Predicted_RUL"] - test_report["Actual_RUL"]
    test_report.to_csv(REPORT_DIR / f"{dataset}_predictions.csv", index=False)

    metadata = {
        "dataset": dataset,
        "best_model": best_name,
        "sensor_columns": sensor_columns,
        "feature_columns": feature_columns,
        "rul_clip": RUL_CLIP,
    }
    joblib.dump(metadata, MODEL_DIR / f"{dataset}_metadata.joblib")
    comparison = {
        name: (item["metrics"] if "metrics" in item else {"error": item["error"]})
        for name, item in results.items()
    }
    (REPORT_DIR / f"{dataset}_model_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    return {
        "best_model": best_name,
        "comparison": comparison,
        "predictions": test_report,
        "engine_count": len(test_features),
    }
