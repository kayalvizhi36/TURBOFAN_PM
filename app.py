import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_dataset, validate_dataset_files
from src.eda import sensor_correlation, rul_distribution, sensor_trend
from src.health_monitor import classify_health
from src.maintenance_alerts import build_alert_table, recommend_action
from src.prediction import load_artifacts, predict_engine_rows
from src.preprocessing import add_training_rul, remove_constant_sensors
from src.train_models import train_all
from utils.config import DATASETS, MODEL_DIR, REPORT_DIR, RUL_CLIP, SCALER_DIR


st.set_page_config(
    page_title="Turbofan PM | Engine Life Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
      --ink: #edf4ff; --muted: #91a4c1; --navy: #080f20; --panel: #111b31;
      --panel2: #141f38; --line: rgba(157,181,220,.13); --blue: #5798ff;
      --cyan: #45d6ec; --violet: #9c76ff; --green: #41d9a1; --amber: #ffbf69;
      --red: #ff7189;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { color: var(--ink); background:
      radial-gradient(ellipse at 68% -12%, rgba(86,83,205,.17), transparent 34%),
      radial-gradient(ellipse at 4% 32%, rgba(24,118,193,.12), transparent 32%),
      #080f20; }
    [data-testid="stHeader"] { background: rgba(8,15,32,.78); }
    [data-testid="stToolbar"] { right: 1.5rem; }
    [data-testid="stMain"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 1500px; padding: 2rem 3rem 4rem; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg,#0d1730 0%,#091326 100%); border-right: 1px solid var(--line); }
    section[data-testid="stSidebar"] { width:292px !important; min-width:292px !important; }
    [data-testid="stSidebar"] > div:first-child { padding: 1.25rem 1rem 1.5rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { color:#b9c9e2; font-weight:600; }
    [data-testid="stSidebar"] [data-testid="stRadio"] > div { gap:.28rem; }
    [data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display:none; }
    [data-testid="stSidebar"] label[data-testid="stRadioOption"] {
      padding:.73rem .85rem; border-radius:12px; transition:all .18s ease; border:1px solid transparent;
    }
    [data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
      color:#f4f8ff; background:linear-gradient(100deg,rgba(49,121,225,.25),rgba(133,86,227,.17));
      border-color:rgba(112,157,255,.25); box-shadow:inset 3px 0 #69a8ff,0 8px 22px rgba(37,71,151,.12);
    }
    [data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {
      background:rgba(78,133,227,.11); color:#fff; transform:translateX(2px);
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label,
    [data-testid="stSidebar"] p { color:#91a4c1; }
    h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:#f3f7ff !important; letter-spacing:-.035em; }
    h1 { font-weight:800 !important; }
    h2 { font-weight:750 !important; }
    p,li,label,.stMarkdown { color:#d5e0f2; }
    [data-testid="stCaptionContainer"] p { color:var(--muted); }
    [data-testid="stMetric"] {
      padding:.15rem 0;
    }
    [data-testid="stMetricLabel"] { color:#96abc8 !important; }
    [data-testid="stMetricValue"] { color:#f1f6ff !important; font-family:'Manrope',sans-serif; }
    [data-testid="stMetricDelta"] { color:#67d9ad !important; }
    [data-testid="stVerticalBlock"] > [data-testid="element-container"] { min-width:0; }
    [data-testid="stTabs"] [role="tab"] { color:#9fb0ca; font-weight:600; }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] { color:#75b5ff; }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:linear-gradient(90deg,#5798ff,#9c76ff); }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
    [data-testid="stTextInput"] input { background:#111c32; border-color:#283957; color:#edf4ff; border-radius:10px; }
    [data-testid="stFileUploader"] { background:#111b31; border:1px dashed #364c70; border-radius:16px; padding:1rem; }
    [data-testid="stAlert"] { border-radius:13px; }
    div.stButton > button, div.stDownloadButton > button {
      border:1px solid rgba(135,167,255,.36); color:#fff; font-weight:700; border-radius:11px;
      padding:.62rem 1.05rem; background:linear-gradient(115deg,#397ded,#7558d8);
      box-shadow:0 8px 24px rgba(65,102,220,.2); transition:transform .18s, box-shadow .18s;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
      color:#fff; border-color:#91b5ff; transform:translateY(-2px); box-shadow:0 12px 30px rgba(70,116,245,.3);
    }
    div.stButton > button:focus:not(:active) { color:#fff; border-color:#91b5ff; }
    .brand { display:flex; align-items:center; gap:12px; padding:.35rem .35rem 1.35rem; }
    .brand-mark { width:43px; height:43px; display:grid; place-items:center; border-radius:14px;
      background:linear-gradient(135deg,#237ce9,#8755e9); font-size:22px;
      box-shadow:0 8px 24px rgba(74,108,235,.35); }
    .brand-name { color:#f3f7ff; font:800 17px 'Manrope',sans-serif; letter-spacing:.1em; }
    .brand-sub { color:#8fa4c5; font-size:11px; margin-top:3px; }
    .side-label { color:#617796; font-size:10px; font-weight:800; letter-spacing:.17em; margin:1.2rem .65rem .6rem; }
    .side-foot { color:#697f9f; font-size:11px; border-top:1px solid var(--line); padding:1rem .5rem 0; margin-top:1rem; }
    .eyebrow { color:#84b6ff; text-transform:uppercase; letter-spacing:.16em; font-weight:800; font-size:11px; }
    .page-title { color:#f4f7ff; font:800 clamp(26px,3vw,38px) 'Manrope',sans-serif; letter-spacing:-.045em; margin:.3rem 0 .35rem; }
    .page-desc { color:#95a8c5; font-size:14px; margin:0 0 1.45rem; line-height:1.65; }
    .hero {
      position:relative; overflow:hidden; display:grid; grid-template-columns:1.13fr .87fr;
      align-items:center; min-height:330px; padding:2.5rem 2.8rem; border-radius:26px;
      border:1px solid rgba(144,170,237,.2);
      background:radial-gradient(ellipse at 78% 50%,rgba(108,83,225,.34),transparent 36%),
        radial-gradient(ellipse at 20% 5%,rgba(40,143,225,.24),transparent 43%),
        linear-gradient(120deg,#132442 0%,#111b36 55%,#1b1d45 100%);
      box-shadow:0 24px 70px rgba(0,0,0,.24);
    }
    .hero:after { content:''; position:absolute; inset:0; pointer-events:none; opacity:.2;
      background-image:radial-gradient(rgba(179,198,255,.8) .7px, transparent .7px); background-size:24px 24px;
      mask-image:linear-gradient(90deg,transparent 20%,black 100%); }
    .hero-copy { position:relative; z-index:2; max-width:620px; }
    .hero-badge { display:inline-flex; align-items:center; gap:8px; padding:7px 11px; border-radius:999px;
      color:#c2d8ff; background:rgba(76,132,238,.15); border:1px solid rgba(134,177,255,.27);
      font-size:10px; font-weight:800; letter-spacing:.11em; }
    .hero-title { color:#fff; font:800 clamp(34px,4vw,54px)/1.07 'Manrope',sans-serif;
      letter-spacing:-.055em; margin:22px 0 15px; }
    .hero-title span { background:linear-gradient(90deg,#65baff,#b098ff); -webkit-background-clip:text;
      background-clip:text; color:transparent; }
    .hero-desc { color:#b5c5df; font-size:15px; line-height:1.75; max-width:580px; margin-bottom:22px; }
    .hero-stat { display:flex; gap:20px; flex-wrap:wrap; color:#aabbd6; font-size:12px; }
    .hero-stat b { color:#f5f8ff; font-size:14px; }
    .engine-art { position:relative; z-index:1; min-height:240px; display:grid; place-items:center; }
    .engine-art svg { width:min(100%,480px); height:auto; filter:drop-shadow(0 22px 35px rgba(42,91,218,.28)); }
    .float-tag { position:absolute; border:1px solid rgba(164,189,255,.21); border-radius:12px;
      padding:10px 13px; background:rgba(12,24,49,.73); backdrop-filter:blur(12px);
      color:#c5d5ef; font-size:11px; box-shadow:0 10px 28px rgba(0,0,0,.2); }
    .float-tag b { color:#fff; display:block; font-size:13px; margin-top:4px; }
    .tag-top { top:-22px; right:3px; } .tag-bottom { bottom:7px; left:3px; }
    .kpi-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:15px; margin:20px 0 28px; }
    .kpi { position:relative; overflow:hidden; min-height:140px; padding:19px 20px; border-radius:18px;
      border:1px solid var(--line); background:linear-gradient(145deg,rgba(21,33,57,.95),rgba(15,25,44,.94));
      box-shadow:0 12px 32px rgba(0,0,0,.14); transition:transform .2s,border-color .2s; }
    .kpi:hover { transform:translateY(-3px); border-color:rgba(111,157,255,.34); }
    .kpi:after { content:''; position:absolute; width:110px; height:110px; border-radius:50%; right:-40px; top:-45px;
      background:var(--glow); filter:blur(24px); opacity:.27; }
    .kpi-top { display:flex; align-items:center; justify-content:space-between; color:#91a5c3; font-size:12px; font-weight:600; }
    .kpi-icon { display:grid; place-items:center; width:34px; height:34px; border-radius:11px; color:var(--accent);
      background:color-mix(in srgb,var(--accent) 15%,transparent); font-size:17px; }
    .kpi-value { position:relative; z-index:1; color:#f1f6ff; font:800 28px 'Manrope',sans-serif; margin-top:14px; }
    .kpi-note { color:#758aa9; font-size:11px; margin-top:3px; }
    .section-head { display:flex; align-items:flex-end; justify-content:space-between; gap:1rem; margin:1.8rem 0 1rem; }
    .section-title { color:#f2f6ff; font:750 21px 'Manrope',sans-serif; letter-spacing:-.03em; }
    .section-note { color:#8398b7; font-size:12px; }
    .glass-card { background:linear-gradient(145deg,rgba(19,31,54,.96),rgba(14,24,43,.96));
      border:1px solid var(--line); border-radius:18px; padding:19px 20px; box-shadow:0 12px 32px rgba(0,0,0,.13); }
    .step-row { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:12px; align-items:stretch; }
    .step { position:relative; min-height:130px; padding:17px 15px; border-radius:16px; overflow:hidden;
      background:linear-gradient(145deg,#172744,#111c32); border:1px solid var(--line); }
    .step-num { color:#70aaff; font:800 11px 'Manrope',sans-serif; letter-spacing:.12em; }
    .step-icon { font-size:22px; margin:12px 0 8px; }
    .step-name { color:#ecf3ff; font-weight:700; font-size:13px; }
    .step-desc { color:#8398b7; font-size:11px; line-height:1.5; margin-top:5px; }
    .model-card { height:100%; min-height:222px; padding:20px; border:1px solid var(--line); border-radius:18px;
      background:linear-gradient(145deg,rgba(20,33,58,.97),rgba(14,24,43,.97)); }
    .model-icon { width:43px;height:43px;display:grid;place-items:center;border-radius:14px;font-size:21px;margin-bottom:16px; }
    .model-title { color:#f0f5ff; font:750 17px 'Manrope',sans-serif; }
    .model-desc { color:#94a7c4; font-size:12px; line-height:1.6; min-height:40px; margin:8px 0 13px; }
    .status-pill { display:inline-flex; align-items:center; gap:6px; border-radius:999px; padding:5px 9px;
      font-size:10px; font-weight:800; letter-spacing:.03em; border:1px solid var(--line); }
    .alert-card { padding:17px 19px; border-radius:16px; margin:.6rem 0; background:#121e34; border:1px solid var(--line); }
    .alert-row { display:flex; justify-content:space-between; align-items:flex-start; gap:15px; }
    .alert-engine { color:#f3f7ff; font:750 16px 'Manrope',sans-serif; }
    .alert-text { color:#92a6c4; font-size:12px; line-height:1.6; margin-top:5px; }
    .alert-rul { color:#fff; font:800 24px 'Manrope',sans-serif; white-space:nowrap; }
    .about-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; }
    .about-card { padding:20px; border-radius:17px; border:1px solid var(--line); background:#121e34; }
    .about-card h3 { font-size:16px !important; margin:.2rem 0 .55rem; }
    .about-card p,.about-card li { color:#9aacc7; font-size:13px; line-height:1.7; }
    .callout { padding:15px 18px; border-radius:14px; border:1px solid rgba(85,163,232,.23);
      background:linear-gradient(100deg,rgba(33,112,169,.14),rgba(111,79,192,.12)); color:#bed1ed; }
    .empty-state { padding:26px; border:1px dashed #3a4f70; border-radius:16px; background:rgba(17,29,51,.72);
      color:#9eb0ca; text-align:center; }
    .plotly-chart { border:1px solid var(--line); border-radius:16px; overflow:hidden; }
    @media(max-width:1000px) {
      [data-testid="stMainBlockContainer"] { padding:1.5rem 1.5rem 3rem; }
      .hero { grid-template-columns:1fr .75fr; padding:2rem; }
      .kpi-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
      .step-row { grid-template-columns:repeat(3,minmax(0,1fr)); }
    }
    @media(max-width:700px) {
      [data-testid="stMainBlockContainer"] { padding:1.2rem .9rem 2.5rem; }
      .hero { grid-template-columns:1fr; padding:1.6rem; }
      .engine-art { min-height:190px; }
      .float-tag { display:none; }
      .hero-title { font-size:36px; }
      .kpi-grid { grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }
      .kpi { padding:15px; min-height:125px; }
      .kpi-value { font-size:23px; }
      .step-row { grid-template-columns:repeat(2,minmax(0,1fr)); }
      .about-grid { grid-template-columns:1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


PAGES = [
    ("🏠", "Overview"),
    ("🗂️", "Dataset Explorer"),
    ("📊", "Data Analysis"),
    ("🧠", "Model Training"),
    ("🎯", "RUL Prediction"),
    ("💠", "Engine Health"),
    ("🚨", "Maintenance Alerts"),
    ("📈", "Model Performance"),
    ("✦", "About Project"),
]

valid, missing = validate_dataset_files()

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">✈</div><div>'
        '<div class="brand-name">TURBOFAN PM</div>'
        '<div class="brand-sub">Predictive Maintenance Platform</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-label">WORKSPACE</div>', unsafe_allow_html=True)
    selected_page = st.radio(
        "Navigation",
        [f"{icon}  {name}" for icon, name in PAGES],
        label_visibility="collapsed",
        key="navigation",
    )
    page = selected_page.split("  ", 1)[-1]
    st.markdown('<div class="side-label">ACTIVE DATASET</div>', unsafe_allow_html=True)
    dataset = st.selectbox("Dataset", DATASETS, index=0, label_visibility="collapsed")
    st.markdown(
        '<div class="side-foot">CMAPSS ENGINE INTELLIGENCE<br>'
        '<span style="color:#76aaff">●</span> Decision-support analytics'
        '</div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def cached_test_data(dataset_name):
    return load_dataset(dataset_name, "test")


@st.cache_data(show_spinner=False)
def cached_train_data(dataset_name):
    return add_training_rul(load_dataset(dataset_name, "train"), RUL_CLIP)


def load_report(dataset_name):
    path = REPORT_DIR / f"{dataset_name}_predictions.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_comparison(dataset_name):
    path = REPORT_DIR / f"{dataset_name}_model_comparison.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def page_header(title, description, eyebrow="ENGINE LIFE INTELLIGENCE"):
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div><div class="page-title">{title}</div>'
        f'<div class="page-desc">{description}</div>',
        unsafe_allow_html=True,
    )


def section(title, note=""):
    st.markdown(
        f'<div class="section-head"><div class="section-title">{title}</div>'
        f'<div class="section-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def kpi_card(title, value, note, icon, accent):
    st.markdown(
        f'<div class="kpi" style="--accent:{accent};--glow:{accent}">'
        f'<div class="kpi-top"><span>{title}</span><span class="kpi-icon">{icon}</span></div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def kpi_row(items, per_row=2):
    for start in range(0, len(items), per_row):
        columns = st.columns(min(per_row, len(items) - start), gap="small")
        for column, item in zip(columns, items[start:start + per_row]):
            with column:
                kpi_card(*item)


def styled_plot(fig, height=360):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,23,41,.75)",
        font={"family": "DM Sans, sans-serif", "color": "#bdcbe1", "size": 12},
        title={"font": {"family": "Manrope, sans-serif", "size": 16, "color": "#edf4ff"}},
        margin={"l": 22, "r": 18, "t": 52, "b": 24},
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"color": "#b7c8e0"}},
        colorway=["#5b9cff", "#9d7bff", "#43d7e9", "#f7b866", "#50d7a4", "#fc7594"],
    )
    fig.update_xaxes(gridcolor="rgba(147,169,206,.11)", zerolinecolor="rgba(147,169,206,.12)")
    fig.update_yaxes(gridcolor="rgba(147,169,206,.11)", zerolinecolor="rgba(147,169,206,.12)")
    return fig


def render_empty(message, detail="Train a model to generate real predictions and evaluation metrics."):
    st.markdown(
        f'<div class="empty-state"><div style="font-size:28px;margin-bottom:8px">✧</div>'
        f'<b style="color:#dfeaff">{message}</b><br><span style="font-size:12px">{detail}</span></div>',
        unsafe_allow_html=True,
    )


def get_model_status(dataset_name):
    path = MODEL_DIR / f"{dataset_name}_metadata.joblib"
    if path.exists():
        try:
            import joblib
            metadata = joblib.load(path)
            return f"Ready · {metadata.get('best_model', 'Model')}"
        except Exception as exc:
            return f"Artifact error: {exc}"
    return "Not trained"


def get_saved_model_results(dataset_name):
    active = st.session_state.get(f"{dataset_name}_training")
    if active:
        return active.get("comparison", {})
    return load_comparison(dataset_name)


if not valid:
    st.warning("Some C-MAPSS files are missing. Place the 12 dataset files in the project's `data/` directory.")
    with st.expander("Missing dataset files"):
        st.write("\n".join(missing))


if page == "Overview":
    if valid:
        test = cached_test_data(dataset)
        report = load_report(dataset)
        engine_count = int(test["unit_number"].nunique())
        critical_count = int((report["Predicted_RUL"] < 20).sum()) if not report.empty else None
        average_rul = float(report["Predicted_RUL"].mean()) if not report.empty else None
    else:
        engine_count, critical_count, average_rul = None, None, None
        report = pd.DataFrame()
    model_status = get_model_status(dataset)
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-copy">
            <div class="hero-badge"><span style="color:#6ee7ff">✦</span> AI POWERED PREDICTIVE MAINTENANCE</div>
            <div class="hero-title">Predict Engine Failure<br><span>Before It Happens.</span></div>
            <div class="hero-desc">Turn turbofan sensor histories into actionable engine-life intelligence.
            Explore degradation, estimate remaining useful life, and prioritize maintenance with data-driven insight.</div>
            <div class="hero-stat"><span>SELECTED FLEET<br><b>{dataset}</b></span>
              <span>MODEL STATUS<br><b>{model_status}</b></span>
              <span>DATA SOURCE<br><b>NASA C-MAPSS</b></span></div>
          </div>
          <div class="engine-art">
            <div class="float-tag tag-top">PREDICTIVE SIGNAL<b>Sensor telemetry · 21 channels</b></div>
            <div class="float-tag tag-bottom">ENGINE HEALTH<b>Life-cycle intelligence</b></div>
            <svg viewBox="0 0 520 290" role="img" aria-label="Illustration of a turbofan engine">
              <defs>
                <linearGradient id="cowl" x1="0" x2="1"><stop stop-color="#6fd9ff"/><stop offset=".42" stop-color="#518dff"/><stop offset="1" stop-color="#9b72ff"/></linearGradient>
                <linearGradient id="body" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#d5e7ff"/><stop offset=".48" stop-color="#6587bd"/><stop offset="1" stop-color="#243d68"/></linearGradient>
                <radialGradient id="fan"><stop stop-color="#13244a"/><stop offset=".67" stop-color="#304f82"/><stop offset="1" stop-color="#80cfff"/></radialGradient>
                <filter id="glow"><feGaussianBlur stdDeviation="9"/></filter>
              </defs>
              <ellipse cx="273" cy="238" rx="180" ry="19" fill="#4a8dff" opacity=".22" filter="url(#glow)"/>
              <path d="M75 132 C102 100 146 84 207 84 L402 101 Q452 112 462 143 Q451 177 402 190 L207 206 Q137 207 94 178Z" fill="url(#body)" stroke="#9bb9e9" stroke-opacity=".5" stroke-width="2"/>
              <path d="M216 96 L395 108 Q429 116 440 143 Q428 170 395 180 L216 194Z" fill="#101d37" stroke="#78b8ff" stroke-opacity=".55" stroke-width="2"/>
              <path d="M242 108 L393 118 Q419 125 426 143 Q418 161 393 169 L242 181Z" fill="#162745"/>
              <ellipse cx="216" cy="143" rx="54" ry="76" fill="url(#cowl)" opacity=".92"/>
              <ellipse cx="216" cy="143" rx="42" ry="62" fill="url(#fan)" stroke="#bce9ff" stroke-width="2"/>
              <g transform="translate(216 143)" fill="#b7e5ff">
                <path d="M0-51 Q17-31 6-7 Q-2-2-6-13Z"/>
                <path d="M0-51 Q17-31 6-7 Q-2-2-6-13Z" transform="rotate(45)"/>
                <path d="M0-51 Q17-31 6-7 Q-2-2-6-13Z" transform="rotate(90)"/>
                <path d="M0-51 Q17-31 6-7 Q-2-2-6-13Z" transform="rotate(135)"/>
                <path d="M0-51 Q17-31 6-7 Q-2-2-6-13Z" transform="rotate(180)"/>
                <path d="M0-51 Q17-31 6-7 Q-2-2-6-13Z" transform="rotate(225)"/>
                <path d="M0-51 Q17-31 6-7 Q-2-2-6-13Z" transform="rotate(270)"/>
                <path d="M0-51 Q17-31 6-7 Q-2-2-6-13Z" transform="rotate(315)"/>
                <circle r="10" fill="#d6edff"/>
              </g>
              <path d="M275 88 Q284 61 320 60 L350 64 L338 100Z" fill="url(#body)" stroke="#8eb8f0"/>
              <path d="M279 198 Q291 226 322 227 L349 220 L338 186Z" fill="url(#body)" stroke="#8eb8f0"/>
              <path d="M448 122 L495 128 L503 143 L495 158 L448 164Z" fill="#182949" stroke="#78a9ed" stroke-width="2"/>
              <path d="M477 132 L514 139 L514 147 L477 154Z" fill="#59c6ff" opacity=".7"/>
              <path d="M137 98 Q101 105 85 143 Q101 180 137 188" fill="none" stroke="#c5eaff" stroke-opacity=".65" stroke-width="3"/>
              <circle cx="158" cy="96" r="3" fill="#d7f3ff"/><circle cx="172" cy="189" r="3" fill="#d7f3ff"/>
              <path d="M120 226 H425" stroke="#83a6d9" stroke-opacity=".3" stroke-dasharray="3 8"/>
              <circle cx="420" cy="75" r="3" fill="#4edcf0"/><circle cx="444" cy="87" r="2" fill="#a88aff"/>
              <circle cx="100" cy="65" r="2" fill="#60b5ff"/>
            </svg>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    kpi_row([
        ("Total Engines Analyzed", f"{engine_count:,}" if engine_count is not None else "—",
         f"Test trajectories in {dataset}" if engine_count is not None else "Dataset unavailable", "✈", "#5b9cff"),
        ("Critical Engines", f"{critical_count:,}" if critical_count is not None else "—",
         "Predicted below 20 cycles" if critical_count is not None else "Train to produce predictions", "⚠", "#ff7189"),
        ("Average Predicted RUL", f"{average_rul:.1f}" if average_rul is not None else "—",
         "Cycles remaining · selected fleet" if average_rul is not None else "No saved fleet predictions yet", "◷", "#9c76ff"),
        ("Selected Dataset", dataset, "Operating conditions and fault modes", "▦", "#45d6ec"),
    ])
    section("How Our AI Works", "From raw telemetry to maintenance insight")
    steps = [
        ("01", "🛰️", "Collect signals", "Read operating settings and sensor cycles."),
        ("02", "⚙️", "Prepare data", "Build RUL labels and trajectory features."),
        ("03", "🧠", "Train models", "Compare models with held-out engines."),
        ("04", "🎯", "Estimate life", "Predict RUL from latest engine readings."),
        ("05", "🛠️", "Prioritize care", "Translate estimates into monitoring alerts."),
    ]
    st.markdown(
        '<div class="step-row">' + "".join(
            f'<div class="step"><div class="step-num">{number} / PROCESS</div>'
            f'<div class="step-icon">{icon}</div><div class="step-name">{name}</div>'
            f'<div class="step-desc">{description}</div></div>'
            for number, icon, name, description in steps
        ) + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="callout">⚠️ Predictions are decision-support estimates only and do not replace '
        'certified aviation maintenance procedures.</div>',
        unsafe_allow_html=True,
    )


elif page == "Dataset Explorer":
    page_header("Dataset Explorer", "Inspect NASA C-MAPSS trajectories, sensor distributions, and data quality.")
    if valid:
        train = cached_train_data(dataset)
        test = cached_test_data(dataset)
        rul = train["RUL"]
        c1, c2, c3, c4 = st.columns(4)
        with c1: st.metric("Training engines", f"{train['unit_number'].nunique():,}")
        with c2: st.metric("Test engines", f"{test['unit_number'].nunique():,}")
        with c3: st.metric("Training cycles", f"{len(train):,}")
        with c4: st.metric("Sensors", len([c for c in train if c.startswith("sensor_")]))
        tabs = st.tabs(["Trajectory preview", "Sensor statistics", "Data quality", "Dataset profile"])
        with tabs[0]:
            section("Training trajectory records", "RUL labels shown with configured 125-cycle cap")
            rows = st.select_slider("Preview rows", options=[25, 50, 100, 250, 500], value=100)
            st.dataframe(train.head(rows), use_container_width=True, height=390)
        with tabs[1]:
            sensors = remove_constant_sensors(train)
            selected_sensors = st.multiselect("Sensor channels", sensors, default=sensors[:8])
            if selected_sensors:
                stats = train[selected_sensors].describe().T.reset_index(names="Sensor")
                st.dataframe(stats, use_container_width=True)
                st.plotly_chart(styled_plot(px.box(
                    train.melt(value_vars=selected_sensors, var_name="Sensor", value_name="Reading"),
                    x="Sensor", y="Reading", color="Sensor", title="Sensor value distributions",
                ), 360), use_container_width=True)
            else:
                st.info("Select one or more channels to view statistics.")
        with tabs[2]:
            missing_values = train.isna().sum().rename("Missing").to_frame()
            missing_values["Percent"] = (missing_values["Missing"] / max(1, len(train)) * 100).round(3)
            left, right = st.columns([1, 1.4])
            with left:
                st.metric("Missing cells", f"{int(missing_values['Missing'].sum()):,}")
                st.metric("Duplicate rows", f"{int(train.duplicated().sum()):,}")
                if missing_values["Missing"].sum() == 0:
                    st.success("No missing cells found in training trajectories.")
            with right:
                st.dataframe(missing_values[missing_values["Missing"] > 0] if missing_values["Missing"].sum() else missing_values.head(0),
                             use_container_width=True)
            st.caption("Input files contain space-delimited trajectories. Blank trailing fields are ignored during loading.")
        with tabs[3]:
            left, right = st.columns(2)
            with left:
                st.markdown('<div class="glass-card"><b>NASA C-MAPSS</b><p style="color:#9aacc7">Simulated turbofan engine degradation trajectories with three operating settings and 21 sensor measurements. The four subsets vary in operating-condition and fault-mode complexity.</p></div>', unsafe_allow_html=True)
            with right:
                summary = pd.DataFrame({
                    "Measure": ["Operating settings", "Fault modes", "RUL clipping", "Train cycle range"],
                    "Value": [
                        "3 settings · condition count varies by subset",
                        "1–2 fault modes depending on subset",
                        f"{RUL_CLIP} cycles",
                        f"{train['cycle'].min()}–{train['cycle'].max()}",
                    ],
                })
                st.dataframe(summary, hide_index=True, use_container_width=True)
            st.plotly_chart(styled_plot(px.histogram(train, x="RUL", nbins=36,
                title="Training-set RUL distribution", color_discrete_sequence=["#688fff"]), 300),
                use_container_width=True)
    else:
        render_empty("Dataset files are unavailable", "Restore the required NASA files in data/ to explore this subset.")


elif page == "Data Analysis":
    page_header("Data Analysis", "Explore degradation patterns, sensor relationships, operating settings, and engine life cycles.")
    if valid:
        train = cached_train_data(dataset)
        sensors = remove_constant_sensors(train)
        controls = st.columns([1, 1, 2])
        sensor = controls[0].selectbox("Sensor channel", sensors)
        engine_id = controls[1].selectbox("Engine trajectory", sorted(train["unit_number"].unique()))
        chart_view = controls[2].selectbox("Analysis view", ["Sensor trend", "Sensor distribution", "Healthy vs degraded"])
        if chart_view == "Sensor trend":
            figure = sensor_trend(train, sensor, int(engine_id))
            figure.update_traces(line={"color": "#65adff", "width": 3}, fill="tozeroy",
                                 fillcolor="rgba(69,150,255,.10)")
        elif chart_view == "Sensor distribution":
            figure = px.violin(train, x="RUL", y=sensor, color="RUL",
                               color_continuous_scale=["#44d5ed", "#9b76ff"], box=True,
                               title=f"{sensor} distribution through engine life")
        else:
            frame = train.copy()
            frame["Condition"] = frame["RUL"].apply(lambda value: "Healthy · ≥100 cycles" if value >= 100 else "Degraded · <100 cycles")
            figure = px.box(frame, x="Condition", y=sensor, color="Condition",
                            color_discrete_sequence=["#4ed6ac", "#a079ff"],
                            title=f"Healthy vs degraded readings · {sensor}")
        left, right = st.columns([1.45, 1])
        with left:
            st.plotly_chart(styled_plot(figure, 390), use_container_width=True)
        with right:
            st.plotly_chart(styled_plot(rul_distribution(train), 390), use_container_width=True)
        section("Sensor relationship map", "Correlation across non-constant sensor channels")
        st.plotly_chart(styled_plot(sensor_correlation(train, sensors), 490), use_container_width=True)
        section("Operational settings", "How operating conditions vary across observed cycles")
        setting_columns = [column for column in train.columns if column.startswith("setting_")]
        setting_frame = train.groupby("cycle", as_index=False)[setting_columns].mean().melt(
            id_vars="cycle", var_name="Setting", value_name="Mean reading")
        st.plotly_chart(styled_plot(px.line(setting_frame, x="cycle", y="Mean reading",
            color="Setting", title="Fleet mean operating settings by cycle"), 330), use_container_width=True)
        cycle_frame = train.groupby("unit_number", as_index=False)["cycle"].max().rename(columns={"cycle": "Engine life (cycles)"})
        st.plotly_chart(styled_plot(px.histogram(cycle_frame, x="Engine life (cycles)", nbins=30,
            title="Training engine life-cycle distribution", color_discrete_sequence=["#8e78ff"]), 310),
            use_container_width=True)
    else:
        render_empty("Analysis awaits dataset files")


elif page == "Model Training":
    page_header("Model Training", "Train and compare the project’s RUL estimators using engine-wise holdout validation.")
    comparisons = get_saved_model_results(dataset)
    models = [
        ("RandomForest", "🌲", "Ensemble of decision trees over engineered sensor and trajectory features.", "#62a5ff"),
        ("XGBoost", "⚡", "Gradient-boosted trees for robust nonlinear degradation patterns.", "#a281ff"),
        ("LSTM", "⏱️", "Sequence model learning temporal patterns across recent sensor cycles.", "#41d7dc"),
    ]
    cols = st.columns(3)
    train_requested = False
    for column, (key, icon, description, accent) in zip(cols, models):
        metrics = comparisons.get(key, {})
        is_trained = bool(metrics) and "error" not in metrics
        status_color = "#54d7a4" if is_trained else ("#ffbf69" if "error" in metrics else "#93a6c4")
        status_text = "TRAINED" if is_trained else ("UNAVAILABLE" if "error" in metrics else "NOT TRAINED")
        with column:
            st.markdown(
                f'<div class="model-card"><div class="model-icon" style="color:{accent};background:{accent}20">{icon}</div>'
                f'<div class="model-title">{key}</div><div class="model-desc">{description}</div>'
                f'<span class="status-pill" style="color:{status_color};background:{status_color}12">{status_text}</span>',
                unsafe_allow_html=True,
            )
            if is_trained:
                m1, m2 = st.columns(2)
                m1.metric("RMSE", f"{metrics['RMSE']:.2f}")
                m2.metric("MAE", f"{metrics['MAE']:.2f}")
            elif "error" in metrics:
                st.caption(str(metrics["error"]))
            if st.button("Train comparison suite", key=f"train_{key}", use_container_width=True,
                         help="Runs the existing full comparison so models use the same validation split."):
                train_requested = True
            st.markdown("</div>", unsafe_allow_html=True)
    st.caption("The existing training pipeline trains all available models together and selects the best validation RMSE; each action below runs that consistent suite.")
    lightweight = st.toggle("Lightweight training", value=True, help="Faster model sizes for demonstrations. Turn off for the full training configuration.")
    if train_requested:
        if not valid:
            st.error("Missing dataset files. Training stopped.")
        else:
            with st.spinner(f"Training and evaluating models on {dataset}..."):
                try:
                    output = train_all(dataset, lightweight)
                    st.session_state[f"{dataset}_training"] = output
                    st.success(f"Training complete. Best model: {output['best_model']}. Predictions and evaluation report saved.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")
    comparisons = get_saved_model_results(dataset)
    if comparisons:
        section("Validation scorecard", f"Best model selected by RMSE · {dataset}")
        score_rows = []
        for name, result in comparisons.items():
            if "error" in result:
                score_rows.append({"Model": name, "Status": "Unavailable", "Details": result["error"]})
            else:
                score_rows.append({"Model": name, "Status": "Evaluated", **result})
        metric_frame = pd.DataFrame(score_rows)
        st.dataframe(metric_frame, hide_index=True, use_container_width=True)
        valid_scores = [row for row in score_rows if row["Status"] == "Evaluated"]
        if valid_scores:
            chart = px.bar(pd.DataFrame(valid_scores), x="Model", y="RMSE", color="Model",
                           title="Validation RMSE · lower is better", text_auto=".2f")
            st.plotly_chart(styled_plot(chart, 320), use_container_width=True)
    else:
        render_empty("No trained model results for this subset")


elif page == "RUL Prediction":
    page_header("RUL Prediction", "Select an engine trajectory or upload sensor history for a model-backed RUL estimate.")
    if valid:
        test = cached_test_data(dataset)
        artifacts_exist = (MODEL_DIR / f"{dataset}_metadata.joblib").exists()
        controls, engine_chart = st.columns([.82, 1.18], gap="large")
        with controls:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("#### Select engine")
            engine_id = st.selectbox("Test engine ID", sorted(test["unit_number"].unique()))
            engine = test[test["unit_number"] == engine_id].sort_values("cycle")
            sensor_list = remove_constant_sensors(test)
            sensor = st.selectbox("Sensor channel", sensor_list)
            st.metric("Observed cycles", f"{int(engine['cycle'].max()):,}")
            st.metric("Sensors monitored", len(sensor_list))
            st.markdown("</div>", unsafe_allow_html=True)
            predict_clicked = st.button("✦  Generate RUL estimate", type="primary", use_container_width=True)
            if predict_clicked:
                if not artifacts_exist:
                    st.warning("Train this dataset from Model Training before requesting predictions.")
                else:
                    try:
                        artifacts = load_artifacts(dataset, MODEL_DIR, SCALER_DIR)
                        result = predict_engine_rows(engine, artifacts)
                        st.session_state[f"prediction_{dataset}_{engine_id}"] = result.iloc[0].to_dict()
                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")
        with engine_chart:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown(f"#### Engine {engine_id} · Sensor telemetry")
            fig = px.line(engine, x="cycle", y=sensor, title=f"{sensor} across observed engine life")
            fig.update_traces(line={"color": "#66b5ff", "width": 3})
            st.plotly_chart(styled_plot(fig, 310), use_container_width=True)
            st.caption("The selected sensor view is historical. The trained model evaluates the complete latest-cycle feature vector.")
            st.markdown("</div>", unsafe_allow_html=True)
        result_dict = st.session_state.get(f"prediction_{dataset}_{engine_id}")
        if result_dict:
            predicted_rul = float(result_dict["Predicted_RUL"])
            status = classify_health(predicted_rul)
            max_display = max(100.0, predicted_rul)
            progress = min(1.0, predicted_rul / max_display)
            color = "#ff7189" if predicted_rul < 20 else "#ffbf69" if predicted_rul < 50 else "#9c76ff" if predicted_rul < 100 else "#41d9a1"
            recommendation = recommend_action(predicted_rul)
            section("Prediction result", f"Engine {engine_id} · {dataset} · selected saved model")
            res1, res2 = st.columns([.9, 1.1], gap="large")
            with res1:
                st.markdown(
                    f'<div class="glass-card" style="text-align:center;padding:25px">'
                    f'<div class="eyebrow">PREDICTED REMAINING USEFUL LIFE</div>'
                    f'<div style="color:#fff;font:800 58px Manrope,sans-serif;margin:12px 0 2px">{predicted_rul:.1f}'
                    f'<span style="font-size:18px;color:#93a8c7"> cycles</span></div>'
                    f'<div class="status-pill" style="color:{color};background:{color}18;border-color:{color}50">{status.upper()}</div>'
                    f'<div style="height:10px"></div>'
                    f'<div style="height:8px;border-radius:99px;background:#253550;overflow:hidden">'
                    f'<div style="width:{progress*100:.1f}%;height:100%;background:linear-gradient(90deg,#559dff,{color});border-radius:99px"></div></div>'
                    f'<div style="color:#8297b6;font-size:11px;margin-top:8px">Health warning band · application thresholds only</div></div>',
                    unsafe_allow_html=True,
                )
            with res2:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown("#### Maintenance guidance")
                st.markdown(f"<div style='color:#d9e5f7;line-height:1.7'>{recommendation}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='color:#8ba0bd;font-size:12px;margin-top:18px'>Engine <b style='color:#eaf1ff'>{engine_id}</b> · Last observed cycle <b style='color:#eaf1ff'>{int(engine['cycle'].max())}</b></div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Upload sensor history")
        st.caption("CSV must include unit_number, cycle, setting_1–3, and sensor_1–21.")
        uploaded = st.file_uploader("Upload C-MAPSS-format CSV", type=["csv"], key="prediction_upload")
        if uploaded:
            try:
                uploaded_frame = pd.read_csv(uploaded)
                required = {"unit_number", "cycle"} | {f"setting_{i}" for i in range(1, 4)} | {f"sensor_{i}" for i in range(1, 22)}
                absent = sorted(required - set(uploaded_frame.columns))
                if absent:
                    st.error("CSV is missing required columns: " + ", ".join(absent))
                elif not artifacts_exist:
                    st.warning("Train the selected dataset before predicting uploaded sensor data.")
                else:
                    artifacts = load_artifacts(dataset, MODEL_DIR, SCALER_DIR)
                    uploaded_results = predict_engine_rows(uploaded_frame, artifacts)
                    uploaded_alerts = build_alert_table(uploaded_results)
                    st.success("Prediction generated from the saved model and uploaded sensor trajectories.")
                    st.dataframe(uploaded_alerts, use_container_width=True)
            except Exception as exc:
                st.error(f"Invalid upload or prediction error: {exc}")
    else:
        render_empty("Prediction is unavailable without dataset files")


elif page == "Engine Health":
    page_header("Engine Health", "Fleet-level RUL estimates, health categories, and inspection priorities.")
    report = load_report(dataset)
    if report.empty:
        render_empty(f"No saved predictions for {dataset}")
    else:
        alerts = build_alert_table(report)
        distribution = alerts["Health_Status"].value_counts()
        kpi_row([
            (status, f"{int(distribution.get(status, 0)):,}", "Engines in status category", "●", color)
            for status, color in [
                ("Healthy", "#41d9a1"), ("Normal Monitoring", "#5b9cff"),
                ("Maintenance Recommended", "#ffbf69"), ("Critical", "#ff7189"),
            ]
        ])
        section("Fleet RUL map", f"{len(alerts)} test engines · sorted by estimated remaining cycles")
        chart = px.scatter(alerts, x="Engine_ID", y="Predicted_RUL", color="Health_Status",
                           hover_data=["Actual_RUL", "Recommendation"],
                           color_discrete_map={"Healthy": "#41d9a1", "Normal Monitoring": "#5b9cff",
                             "Maintenance Recommended": "#ffbf69", "Critical": "#ff7189"},
                           title="Predicted RUL by test engine")
        st.plotly_chart(styled_plot(chart, 370), use_container_width=True)
        left, right = st.columns([1.35, .65])
        with left:
            status_options = sorted(alerts["Health_Status"].unique())
            chosen_status = st.multiselect("Filter status", status_options, default=status_options)
            filtered = alerts[alerts["Health_Status"].isin(chosen_status)]
            st.dataframe(filtered.sort_values("Predicted_RUL"), use_container_width=True, height=390)
        with right:
            donut = px.pie(alerts, names="Health_Status", hole=.68, title="Fleet health distribution",
                           color="Health_Status", color_discrete_map={
                               "Healthy": "#41d9a1", "Normal Monitoring": "#5b9cff",
                               "Maintenance Recommended": "#ffbf69", "Critical": "#ff7189"})
            st.plotly_chart(styled_plot(donut, 360), use_container_width=True)
        st.caption("Thresholds are application warning categories, not certified aviation safety limits.")


elif page == "Maintenance Alerts":
    page_header("Maintenance Alerts", "Prioritize engine follow-up using actual model predictions and configurable application warning bands.")
    report = load_report(dataset)
    if report.empty:
        render_empty(f"No alert data for {dataset}")
    else:
        alerts = build_alert_table(report).sort_values("Predicted_RUL")
        counts = alerts["Health_Status"].value_counts()
        top = st.columns(4)
        for column, status, color in zip(top,
            ["Healthy", "Normal Monitoring", "Maintenance Recommended", "Critical"],
            ["#41d9a1", "#5b9cff", "#ffbf69", "#ff7189"]):
            with column:
                st.markdown(f'<div class="glass-card" style="border-top:2px solid {color}">'
                    f'<div style="color:#92a6c4;font-size:12px">{status}</div>'
                    f'<div style="color:#fff;font:800 28px Manrope;margin-top:8px">{int(counts.get(status,0))}</div>'
                    f'<div style="color:#788eae;font-size:11px">engines</div></div>', unsafe_allow_html=True)
        section("Priority queue", "Lowest predicted RUL first")
        filter_options = ["Critical", "Maintenance Recommended", "Normal Monitoring", "Healthy"]
        selected_statuses = st.multiselect("Show health categories", filter_options, default=filter_options)
        visible_alerts = alerts[alerts["Health_Status"].isin(selected_statuses)]
        for _, row in visible_alerts.head(30).iterrows():
            status = row["Health_Status"]
            color = {"Healthy": "#41d9a1", "Normal Monitoring": "#5b9cff",
                     "Maintenance Recommended": "#ffbf69", "Critical": "#ff7189"}[status]
            st.markdown(
                f'<div class="alert-card" style="border-left:3px solid {color}"><div class="alert-row">'
                f'<div><div class="alert-engine">Engine {int(row["Engine_ID"])} '
                f'<span class="status-pill" style="color:{color};background:{color}15">{status}</span></div>'
                f'<div class="alert-text">{row["Recommendation"]}<br>{float(row["Prediction_Error"]):+.1f} cycle prediction error versus provided test RUL.</div></div>'
                f'<div class="alert-rul">{float(row["Predicted_RUL"]):.1f}<div style="color:#8398b7;font:500 10px DM Sans;text-align:right">cycles</div></div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        st.markdown('<div class="callout">⚠️ Model alerts are decision-support estimates and must not replace certified aviation maintenance procedures.</div>', unsafe_allow_html=True)


elif page == "Model Performance":
    page_header("Model Performance", "Review measured validation scores, test predictions, and error patterns for the selected subset.")
    comparison = load_comparison(dataset)
    report = load_report(dataset)
    model_metrics = [result for result in comparison.values() if isinstance(result, dict) and "RMSE" in result]
    if model_metrics:
        best = min(model_metrics, key=lambda row: row["RMSE"])
        kpi_row([
            (title, value, note, icon, accent)
            for title, value, note, icon, accent in zip(
                ["RMSE", "MAE", "R²", "NASA Score"],
                [f"{best['RMSE']:.2f}", f"{best['MAE']:.2f}", f"{best['R2']:.3f}", f"{best['NASA Score']:.1f}"],
                ["Lower is better", "Mean absolute error", "Coefficient of determination", "Asymmetric penalty sum"],
                ["⌁", "↔", "◒", "◈"], ["#5b9cff", "#45d6ec", "#9c76ff", "#ffbf69"],
            )
        ])
        st.caption("Scores above reflect the validation data recorded during training for the lowest-RMSE model. NASA score is lower-is-better.")
        score_frame = pd.DataFrame([{"Model": name, **values} for name, values in comparison.items()
                                    if isinstance(values, dict) and "RMSE" in values])
        section("Model comparison", "Real validation metrics saved by the training pipeline")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(styled_plot(px.bar(score_frame, x="Model", y="RMSE", color="Model",
                title="RMSE comparison · lower is better", text_auto=".2f"), 330), use_container_width=True)
        with c2:
            st.plotly_chart(styled_plot(px.bar(score_frame, x="Model", y="MAE", color="Model",
                title="MAE comparison · lower is better", text_auto=".2f"), 330), use_container_width=True)
        st.dataframe(score_frame, hide_index=True, use_container_width=True)
    else:
        render_empty("No saved model evaluation metrics", "Run training to calculate validation metrics.")
    if not report.empty:
        section("Test set prediction analysis", f"{len(report)} held-out test engine trajectories")
        c1, c2 = st.columns(2)
        with c1:
            actual_pred = px.scatter(report, x="Actual_RUL", y="Predicted_RUL",
                hover_data=["Engine_ID"], title="Actual vs predicted test RUL")
            maximum = float(max(report["Actual_RUL"].max(), report["Predicted_RUL"].max()))
            actual_pred.add_shape(type="line", x0=0, y0=0, x1=maximum, y1=maximum,
                                  line={"color": "#a98bff", "dash": "dash"})
            st.plotly_chart(styled_plot(actual_pred, 360), use_container_width=True)
        with c2:
            error_chart = px.histogram(report, x="Prediction_Error", nbins=35,
                title="Test prediction error distribution", color_discrete_sequence=["#49d5e5"])
            st.plotly_chart(styled_plot(error_chart, 360), use_container_width=True)
        st.dataframe(report, use_container_width=True, height=300)
        st.download_button("⬇ Download prediction report",
            report.to_csv(index=False).encode("utf-8"), file_name=f"{dataset}_predictions.csv",
            mime="text/csv", type="primary")
    else:
        st.info("No test prediction CSV is saved for this dataset yet.")


elif page == "About Project":
    page_header("About Turbofan PM", "AI-powered engine life prediction, built as an interpretable decision-support demonstration.")
    st.markdown(
        '<div class="hero" style="min-height:220px;grid-template-columns:1fr;background:'
        'radial-gradient(ellipse at 90% 25%,rgba(117,87,224,.24),transparent 38%),'
        'linear-gradient(115deg,#142443,#171b3b)">'
        '<div class="hero-copy"><div class="hero-badge">✦ ENGINEERING PROJECT · PREDICTIVE ANALYTICS</div>'
        '<div class="hero-title" style="font-size:40px">Make engine health<br><span>visible before failure.</span></div>'
        '<div class="hero-desc">Estimate remaining operating cycles from simulated sensor histories and turn model output into a useful fleet monitoring view.</div></div>'
        '<div class="float-tag" style="position:absolute;right:5%;top:30%">MODEL INSIGHT<b>Trajectory → RUL → Action</b></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    cards = [
        ("Project objective", "Estimate Remaining Useful Life (RUL) using engine run-to-failure training trajectories and sensor measurements. Surface degradation patterns and support prioritization."),
        ("Problem statement", "Unexpected turbofan degradation can cause operational disruption. Sensor time series provide a basis for estimating useful life and monitoring changing engine condition."),
        ("NASA C-MAPSS", "Four subsets (FD001–FD004) with unit ID, cycle, three operating settings, and 21 sensors. The subsets vary in operating conditions and simulated fault modes."),
        ("Methods", "Engine-level RUL labels with configurable clipping; training-only scaling; trajectory-derived features; engine-wise train/validation split; separate provided test RUL evaluation."),
        ("Technology stack", "Python · Streamlit · pandas · scikit-learn · XGBoost · TensorFlow/Keras (optional) · Plotly · joblib"),
        ("Future scope", "Explore condition-aware normalization, broader temporal validation, uncertainty intervals, drift monitoring, and integration with approved maintenance workflows."),
    ]
    st.markdown('<div class="about-grid">' + "".join(
        f'<div class="about-card"><h3>{title}</h3><p>{body}</p></div>' for title, body in cards
    ) + "</div>", unsafe_allow_html=True)
    section("Project workflow", "Modular, model-backed analysis")
    st.markdown('<div class="step-row">' + "".join(
        f'<div class="step"><div class="step-num">{i:02} / PIPELINE</div><div class="step-icon">{icon}</div>'
        f'<div class="step-name">{title}</div><div class="step-desc">{desc}</div></div>'
        for i, (icon, title, desc) in enumerate([
            ("📥", "Load", "Read NASA engine trajectories."),
            ("🧹", "Prepare", "Label and engineer features."),
            ("🧠", "Evaluate", "Compare validation models."),
            ("🎯", "Predict", "Score last observed engine cycles."),
            ("🛠️", "Monitor", "Organize results into health bands."),
        ], start=1)
    ) + "</div>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="callout">Safety note: This application demonstrates data science methods on simulated benchmark data. It is not a certified aviation system and must not be used to replace approved inspections, airworthiness decisions, or maintenance procedures.</div>', unsafe_allow_html=True)
