import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def sensor_correlation(frame: pd.DataFrame, sensor_columns: list[str]):
    return px.imshow(
        frame[sensor_columns].corr(), text_auto=False, aspect="auto",
        title="Sensor Correlation Heatmap", color_continuous_scale="RdBu_r",
    )


def rul_distribution(frame: pd.DataFrame):
    return px.histogram(frame, x="RUL", nbins=40, title="Remaining Useful Life Distribution")


def sensor_trend(frame: pd.DataFrame, sensor: str, unit: int):
    engine = frame[frame["unit_number"] == unit].sort_values("cycle")
    return px.line(engine, x="cycle", y=sensor, title=f"{sensor} Degradation Trend - Engine {unit}")
