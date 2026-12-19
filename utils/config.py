from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models" / "saved_models"
SCALER_DIR = PROJECT_ROOT / "models" / "scalers"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
REPORT_DIR = OUTPUT_DIR / "reports"

DATASETS = ("FD001", "FD002", "FD003", "FD004")
RUL_CLIP = 125
LSTM_SEQUENCE_LENGTH = 30
HEALTH_THRESHOLDS = {
    "healthy": 100,
    "normal": 50,
    "maintenance": 20,
}

for directory in (MODEL_DIR, SCALER_DIR, PREDICTION_DIR, REPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
