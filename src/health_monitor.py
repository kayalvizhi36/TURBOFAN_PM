from utils.config import HEALTH_THRESHOLDS


def classify_health(rul: float) -> str:
    rul = float(rul)
    if rul >= HEALTH_THRESHOLDS["healthy"]:
        return "Healthy"
    if rul >= HEALTH_THRESHOLDS["normal"]:
        return "Normal Monitoring"
    if rul >= HEALTH_THRESHOLDS["maintenance"]:
        return "Maintenance Recommended"
    return "Critical"
