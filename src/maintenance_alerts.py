import pandas as pd
from src.health_monitor import classify_health


def build_alert_table(predictions: pd.DataFrame) -> pd.DataFrame:
    result = predictions.copy()
    result["Health_Status"] = result["Predicted_RUL"].apply(classify_health)
    result["Recommendation"] = result["Predicted_RUL"].apply(recommend_action)
    return result


def recommend_action(rul: float) -> str:
    rul = float(rul)
    if rul < 20:
        return "Schedule an engineering inspection immediately."
    if rul < 50:
        return "Plan maintenance and increase monitoring frequency."
    if rul < 100:
        return "Continue routine monitoring and schedule a condition review."
    return "No maintenance action indicated; continue normal operation."
