# AI-Based Predictive Maintenance for Turbofan Engines

A complete Streamlit application for predicting Remaining Useful Life (RUL) using the NASA C-MAPSS turbofan engine degradation datasets (FD001-FD004).

## Features

- Dataset loading and validation for all four C-MAPSS datasets
- RUL labels with configurable 125-cycle clipping
- Sensor normalization fitted only on training data
- Random Forest, XGBoost, and optional LSTM training
- RMSE, MAE, R2, and standard asymmetric NASA scoring
- Engine health statuses and maintenance recommendations
- Interactive Plotly charts and downloadable prediction reports
- Saved models and metadata for reuse

## Dataset setup

The 12 official C-MAPSS files should be in `data/`:

`train_FD001.txt` through `train_FD004.txt`, `test_FD001.txt` through `test_FD004.txt`, and `RUL_FD001.txt` through `RUL_FD004.txt`.

The project mirror download source is the public C-MAPSS repository: https://github.com/cyrilli/TurboEngine_Dataset_NASA

## Installation

```powershell
cd "C:\Internship pro\turbofan_rul_prediction"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

TensorFlow is optional and is not included in the standard install to keep deployment lightweight. To enable LSTM training, install `requirements-lstm.txt` instead.

## Run

```powershell
streamlit run app.py
```

Open the URL printed by Streamlit, typically `http://localhost:8501`.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository (the C-MAPSS `data/` files are included).
2. In Streamlit Community Cloud, create an app from that repository.
3. Select the `main` branch and `app.py` as the entry point.
4. Use Python 3.12 when prompted and deploy. Cloud builds install `requirements.txt`; LSTM is optional.
5. After the build completes, open the assigned `*.streamlit.app` URL.

No Streamlit secrets or API keys are required. Keep any future credentials in the hosting provider's secret manager, never in the repository.

## Usage

1. Select a dataset in the sidebar.
2. Explore the data and EDA charts.
3. Open Model Training and run lightweight or full training.
4. Use RUL Prediction to select an engine or upload a CSV.
5. Review health statuses, maintenance alerts, and performance reports.

## CSV prediction format

CSV uploads should contain C-MAPSS columns: `unit_number`, `cycle`, `setting_1` to `setting_3`, and `sensor_1` to `sensor_21`. The application derives model features from the uploaded engine trajectories.

## Safety notice

All predictions are decision-support estimates and must not replace certified aviation maintenance procedures.
