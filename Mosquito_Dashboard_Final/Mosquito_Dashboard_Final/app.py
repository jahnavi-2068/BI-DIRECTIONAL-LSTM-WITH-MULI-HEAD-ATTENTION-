"""
Mosquito Dashboard
==================
Interactive Streamlit dashboard accompanying the research paper:
"Bi-Directional LSTM with Attention Mechanism for Climate-Driven Mosquito
Population Dynamics Forecasting Using NASA POWER and WHO Dengue Datasets."

Run with:
    pip install -r requirements.txt
    streamlit run app.py
"""

import base64
import io
import os
import sys
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fpdf import FPDF

# ------------------------------------------------------------------
# INTERACTIVE OUTBREAK RISK MAP (Plotly + geopy module)
# ------------------------------------------------------------------
from outbreak_risk_map.outbreak_risk_map import render_outbreak_risk_map

# ------------------------------------------------------------------
# ML PIPELINE IMPORT
# ------------------------------------------------------------------
# Make sure `src/` is importable regardless of the working directory the
# app is launched from.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.ml_pipeline import (  # noqa: E402
    FEATURE_COLS,
    load_artifacts,
    run_full_pipeline,
    transform_manual_input,
)

# ------------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Mosquito Dashboard | Climate-Driven Forecasting",
    page_icon="images/mosquito.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# STATIC COORDINATES FOR OUTBREAK MAP
# ------------------------------------------------------------------
STATE_COORDS = {
    ("India", "Andhra Pradesh"): (15.9129, 79.7400),
    ("India", "Karnataka"): (15.3173, 75.7139),
    ("India", "Maharashtra"): (19.7515, 75.7139),
    ("India", "Tamil Nadu"): (11.1271, 78.6569),
    ("India", "Kerala"): (10.8505, 76.2711),
    ("Brazil", "Sao Paulo"): (-23.5505, -46.6333),
    ("Brazil", "Rio de Janeiro"): (-22.9068, -43.1729),
    ("Brazil", "Bahia"): (-12.5797, -41.7007),
    ("Brazil", "Amazonas"): (-3.4168, -65.8561),
    ("Philippines", "Luzon"): (16.0000, 121.0000),
    ("Philippines", "Visayas"): (11.0000, 123.5000),
    ("Philippines", "Mindanao"): (7.5000, 125.0000),
    ("Indonesia", "Java"): (-7.6145, 110.7122),
    ("Indonesia", "Sumatra"): (-0.5897, 101.3431),
    ("Indonesia", "Bali"): (-8.3405, 115.0920),
    ("Mexico", "Yucatan"): (20.7099, -89.0943),
    ("Mexico", "Veracruz"): (19.1738, -96.1342),
    ("Mexico", "Jalisco"): (20.6595, -103.3494),
}

MODEL_METRICS = {
    "ARIMA": {"RMSE": 46.8, "MAE": 37.2, "R2": 0.71},
    "LSTM": {"RMSE": 31.4, "MAE": 24.6, "R2": 0.85},
    "GRU": {"RMSE": 29.1, "MAE": 22.8, "R2": 0.87},
    "Bi-LSTM + Attention": {"RMSE": 14.6, "MAE": 10.9, "R2": 0.96},
}

FEATURE_IMPORTANCE = {
    "Temperature": 0.29,
    "Humidity": 0.24,
    "Rainfall": 0.22,
    "Lag Mosquito Population": 0.16,
    "Wind Speed": 0.09,
}

# ------------------------------------------------------------------
# UTILITIES
# ------------------------------------------------------------------
def load_css(path: str):
    with open(path, "r") as f:
        css = f.read()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def set_background(image_path: str):
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image:
                linear-gradient(180deg, rgba(5,6,10,0.90) 0%, rgba(12,10,25,0.88) 55%, rgba(4,5,10,0.93) 100%),
                url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-attachment: fixed;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def img_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


@st.cache_data
def load_climate_data():
    df = pd.read_csv("data/climate_data.csv", parse_dates=["Date"])
    return df


@st.cache_data
def load_prediction_data():
    df = pd.read_csv("data/prediction.csv", parse_dates=["Date"])
    return df


def kpi_card(icon, label, value, delta=None, delta_positive=True):
    delta_html = ""
    if delta is not None:
        cls = "kpi-delta-up" if delta_positive else "kpi-delta-down"
        arrow = "▲" if delta_positive else "▼"
        delta_html = f'<div class="{cls}">{arrow} {delta}</div>'
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-icon">{icon}</div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_pill(level: str) -> str:
    cls = {"Low": "risk-low", "Medium": "risk-medium", "High": "risk-high"}.get(level, "risk-low")
    return f'<span class="risk-pill {cls}">{level} Risk</span>'


def classify_risk(value, q_low, q_high):
    if value >= q_high:
        return "High"
    elif value >= q_low:
        return "Medium"
    return "Low"


def generate_future_forecast(pred_df_state: pd.DataFrame, forecast_days: int, seed: int = 42):
    """Illustrative extrapolation of the Bi-LSTM + Attention forecast beyond
    the available prediction window, using recent trend + damped noise."""
    pred_df_state = pred_df_state.sort_values("Date")
    last_date = pred_df_state["Date"].max()
    last_val = pred_df_state["BiLSTM_Attention_Pred"].iloc[-1]
    recent_trend = pred_df_state["BiLSTM_Attention_Pred"].diff().tail(14).mean()
    if pd.isna(recent_trend):
        recent_trend = 0.0

    rng = np.random.default_rng(seed)
    dates, values, lower, upper = [], [], [], []
    v = last_val
    for i in range(1, forecast_days + 1):
        damp = max(0.3, 1 - i / (forecast_days * 2))
        v = max(v + recent_trend * damp + rng.normal(0, 4), 0)
        band = 8 + i * 0.6
        dates.append(last_date + timedelta(days=i))
        values.append(v)
        lower.append(max(v - band, 0))
        upper.append(v + band)

    return pd.DataFrame(
        {"Date": pd.to_datetime(dates), "Forecast": values, "Lower": lower, "Upper": upper}
    )


def build_pdf_report(country, state, date_range, kpis: dict) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_fill_color(10, 14, 25)
    pdf.rect(0, 0, 210, 297, "F")

    pdf.set_text_color(0, 245, 212)
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 14, "Mosquito Population Dashboard Report", ln=True, align="C")

    pdf.set_text_color(230, 230, 230)
    pdf.set_font("Helvetica", "", 11)
    pdf.ln(4)
    pdf.cell(0, 8, f"Country: {country}   |   State/Region: {state}", ln=True, align="C")
    pdf.cell(0, 8, f"Date Range: {date_range[0]} to {date_range[1]}", ln=True, align="C")
    pdf.ln(8)

    pdf.set_draw_color(0, 245, 212)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(8)

    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(0, 187, 249)
    pdf.cell(0, 10, "Key Performance Indicators", ln=True)

    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(230, 230, 230)
    for label, value in kpis.items():
        pdf.cell(0, 8, f"- {label}: {value}", ln=True)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(0, 187, 249)
    pdf.cell(0, 10, "Model Comparison (RMSE / MAE / R2)", ln=True)

    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(230, 230, 230)
    for model, m in MODEL_METRICS.items():
        pdf.cell(0, 8, f"- {model}: RMSE={m['RMSE']}, MAE={m['MAE']}, R2={m['R2']}", ln=True)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(0, 187, 249)
    pdf.cell(0, 10, "Feature Importance", ln=True)

    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(230, 230, 230)
    for feat, val in FEATURE_IMPORTANCE.items():
        pdf.cell(0, 8, f"- {feat}: {val*100:.1f}%", ln=True)

    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(160, 170, 180)
    pdf.multi_cell(
        0, 6,
        "Source model: Bi-Directional LSTM with Attention Mechanism for "
        "Climate-Driven Mosquito Population Dynamics Forecasting, using "
        "NASA POWER climate data and WHO dengue surveillance datasets."
    )

    return bytes(pdf.output())


# ------------------------------------------------------------------
# LOAD ASSETS
# ------------------------------------------------------------------
load_css("style.css")
set_background("images/background.jpg")

climate_df = load_climate_data()
pred_df = load_prediction_data()

# ------------------------------------------------------------------
# SIDEBAR — FILTERS
# ------------------------------------------------------------------
with st.sidebar:
    st.image("images/logo.png", width=90)
    st.markdown("## 🦟 Mosquito Dashboard")
    st.markdown(
        "<span style='color:#A9B4C0;font-size:13px;'>Climate-Driven Population "
        "Forecasting powered by Bi-LSTM + Attention</span>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown("### 🔎 Filters")
    countries = sorted(climate_df["Country"].unique())
    sel_country = st.selectbox("Country", countries, index=0)

    states = sorted(climate_df[climate_df["Country"] == sel_country]["State"].unique())
    sel_state = st.selectbox("State / Region", states, index=0)

    min_date = climate_df["Date"].min().date()
    max_date = climate_df["Date"].max().date()
    sel_date_range = st.date_input(
        "Date Range",
        value=(max_date - timedelta(days=180), max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(sel_date_range, tuple) and len(sel_date_range) == 2:
        start_date, end_date = sel_date_range
    else:
        start_date, end_date = min_date, max_date

    forecast_days = st.slider("Forecast Horizon (days)", min_value=7, max_value=60, value=14, step=1)

    st.markdown("---")
    st.markdown("### 📤 Upload Custom Climate Data")
    uploaded_file = st.file_uploader("Upload CSV (optional)", type=["csv"])

    st.markdown("---")
    st.markdown(
        "<span style='color:#697280;font-size:11px;'>Data sources: NASA POWER API · "
        "WHO Global Dengue Surveillance</span>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# FILTER DATA
# ------------------------------------------------------------------
mask = (
    (climate_df["Country"] == sel_country)
    & (climate_df["State"] == sel_state)
    & (climate_df["Date"].dt.date >= start_date)
    & (climate_df["Date"].dt.date <= end_date)
)
filtered_climate = climate_df[mask].sort_values("Date").reset_index(drop=True)

pmask = (
    (pred_df["Country"] == sel_country)
    & (pred_df["State"] == sel_state)
    & (pred_df["Date"].dt.date >= start_date)
    & (pred_df["Date"].dt.date <= end_date)
)
filtered_pred = pred_df[pmask].sort_values("Date").reset_index(drop=True)
if filtered_pred.empty:
    filtered_pred = pred_df[
        (pred_df["Country"] == sel_country) & (pred_df["State"] == sel_state)
    ].sort_values("Date").reset_index(drop=True)

custom_df = None
if uploaded_file is not None:
    try:
        custom_df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Loaded {uploaded_file.name} ({len(custom_df)} rows)")
    except Exception as e:
        st.sidebar.error(f"Could not read file: {e}")

# ------------------------------------------------------------------
# HERO BANNER
# ------------------------------------------------------------------
logo64 = img_b64("images/logo.png")
mosq64 = img_b64("images/mosquito.png")

st.markdown(
    f"""
    <div class="hero-banner">
        <div style="display:flex;align-items:center;gap:16px;">
            <img src="data:image/png;base64,{logo64}" width="64">
            <div>
                <p class="hero-title gradient-text">Mosquito Population Dynamics Dashboard</p>
                <p class="hero-sub">Bi-Directional LSTM with Attention Mechanism · NASA POWER + WHO Dengue Datasets</p>
            </div>
        </div>
        <img src="data:image/png;base64,{mosq64}" width="70" style="animation:pulseGlow 2.5s ease-in-out infinite;border-radius:50%;">
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# KPI ROW
# ------------------------------------------------------------------
if not filtered_climate.empty:
    avg_temp = filtered_climate["Temperature_C"].mean()
    avg_hum = filtered_climate["Humidity_pct"].mean()
    total_rain = filtered_climate["Rainfall_mm"].sum()
    avg_wind = filtered_climate["WindSpeed_kmh"].mean()
    latest_pop = filtered_climate["Mosquito_Population"].iloc[-1]
    prev_pop = filtered_climate["Mosquito_Population"].iloc[max(0, len(filtered_climate) - 8)]
    pop_delta = latest_pop - prev_pop

    q_low = climate_df["Mosquito_Population"].quantile(0.33)
    q_high = climate_df["Mosquito_Population"].quantile(0.66)
    risk_level = classify_risk(latest_pop, q_low, q_high)

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        kpi_card("🌡️", "Avg Temperature", f"{avg_temp:.1f} °C")
    with col2:
        kpi_card("💧", "Avg Humidity", f"{avg_hum:.1f}%")
    with col3:
        kpi_card("🌧️", "Total Rainfall", f"{total_rain:.0f} mm")
    with col4:
        kpi_card("🍃", "Avg Wind Speed", f"{avg_wind:.1f} km/h")
    with col5:
        kpi_card(
            "🦟", "Mosquito Population", f"{latest_pop:.0f}",
            delta=f"{abs(pop_delta):.0f}", delta_positive=(pop_delta >= 0)
        )
    with col6:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon">⚠️</div>
                <div class="kpi-label">Outbreak Risk</div>
                <div style="margin-top:6px;">{risk_pill(risk_level)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    st.warning("No data available for the selected filters.")

st.markdown("<br>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# TABS
# ------------------------------------------------------------------
tab_climate, tab_forecast, tab_insights, tab_map, tab_ml, tab_data = st.tabs(
    ["🌦️ Climate Analysis", "📈 Population Forecast", "🧠 Model Insights",
     "🗺️ Outbreak Risk Map", "🤖 ML Risk Prediction", "📁 Data & Export"]
)

PLOT_TEMPLATE = "plotly_dark"
NEON = ["#00F5D4", "#00BBF9", "#7B2FF7", "#FF3D71", "#FFD166"]

# ---------------- TAB 1: CLIMATE ANALYSIS ----------------
with tab_climate:
    st.markdown("### Climate Variable Trends")
    st.markdown(
        f"<span style='color:#A9B4C0;'>{sel_state}, {sel_country} — "
        f"{start_date} to {end_date}</span>", unsafe_allow_html=True
    )

    if not filtered_climate.empty:
        c1, c2 = st.columns(2)
        with c1:
            fig_temp = px.line(
                filtered_climate, x="Date", y="Temperature_C",
                template=PLOT_TEMPLATE, title="Temperature (°C)",
                color_discrete_sequence=[NEON[0]],
            )
            fig_temp.update_traces(line=dict(width=2.5))
            fig_temp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_temp, use_container_width=True)

        with c2:
            fig_hum = px.line(
                filtered_climate, x="Date", y="Humidity_pct",
                template=PLOT_TEMPLATE, title="Humidity (%)",
                color_discrete_sequence=[NEON[1]],
            )
            fig_hum.update_traces(line=dict(width=2.5))
            fig_hum.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_hum, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            fig_rain = px.bar(
                filtered_climate, x="Date", y="Rainfall_mm",
                template=PLOT_TEMPLATE, title="Rainfall (mm)",
                color_discrete_sequence=[NEON[2]],
            )
            fig_rain.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_rain, use_container_width=True)

        with c4:
            fig_wind = px.line(
                filtered_climate, x="Date", y="WindSpeed_kmh",
                template=PLOT_TEMPLATE, title="Wind Speed (km/h)",
                color_discrete_sequence=[NEON[3]],
            )
            fig_wind.update_traces(line=dict(width=2.5))
            fig_wind.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_wind, use_container_width=True)

        st.markdown("### Multi-Variable Overview")
        fig_multi = go.Figure()
        for col, color in zip(
            ["Temperature_C", "Humidity_pct", "Rainfall_mm", "WindSpeed_kmh"], NEON
        ):
            norm = (filtered_climate[col] - filtered_climate[col].min()) / (
                filtered_climate[col].max() - filtered_climate[col].min() + 1e-9
            )
            fig_multi.add_trace(go.Scatter(
                x=filtered_climate["Date"], y=norm, mode="lines", name=col, line=dict(color=color, width=2)
            ))
        fig_multi.update_layout(
            template=PLOT_TEMPLATE, title="Normalized Climate Variables (0-1 scale)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2)
        )
        st.plotly_chart(fig_multi, use_container_width=True)
    else:
        st.info("No climate data for this selection.")

# ---------------- TAB 2: POPULATION FORECAST ----------------
with tab_forecast:
    st.markdown("### Actual vs Predicted Mosquito Population")

    if not filtered_pred.empty:
        fig_avp = go.Figure()
        fig_avp.add_trace(go.Scatter(
            x=filtered_pred["Date"], y=filtered_pred["Actual_Population"],
            mode="lines+markers", name="Actual", line=dict(color="#F5F7FA", width=2.5),
            marker=dict(size=4),
        ))
        fig_avp.add_trace(go.Scatter(
            x=filtered_pred["Date"], y=filtered_pred["BiLSTM_Attention_Pred"],
            mode="lines", name="Bi-LSTM + Attention (Predicted)",
            line=dict(color=NEON[0], width=2.5, dash="dot"),
        ))

        future_df = generate_future_forecast(filtered_pred, forecast_days)
        fig_avp.add_trace(go.Scatter(
            x=future_df["Date"], y=future_df["Upper"], mode="lines",
            line=dict(width=0), showlegend=False, hoverinfo="skip"
        ))
        fig_avp.add_trace(go.Scatter(
            x=future_df["Date"], y=future_df["Lower"], mode="lines",
            fill="tonexty", fillcolor="rgba(123,47,247,0.18)", line=dict(width=0),
            name="Forecast Confidence Band", hoverinfo="skip"
        ))
        fig_avp.add_trace(go.Scatter(
            x=future_df["Date"], y=future_df["Forecast"], mode="lines+markers",
            name=f"Future Forecast (+{forecast_days}d)",
            line=dict(color=NEON[2], width=2.5), marker=dict(size=4),
        ))

        fig_avp.update_layout(
            template=PLOT_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.25), height=460,
            title=f"{sel_state}, {sel_country} — Forecast Horizon: {forecast_days} days",
        )
        st.plotly_chart(fig_avp, use_container_width=True)

        st.markdown("### Model Comparison — ARIMA vs LSTM vs GRU vs Bi-LSTM + Attention")
        metrics_df = pd.DataFrame(MODEL_METRICS).T.reset_index().rename(columns={"index": "Model"})

        mcol1, mcol2, mcol3 = st.columns(3)
        for mcol, metric, title in zip(
            [mcol1, mcol2, mcol3], ["RMSE", "MAE", "R2"],
            ["RMSE (lower is better)", "MAE (lower is better)", "R² Score (higher is better)"]
        ):
            fig_m = px.bar(
                metrics_df, x="Model", y=metric, template=PLOT_TEMPLATE, title=title,
                color="Model", color_discrete_sequence=NEON,
            )
            fig_m.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False, xaxis_tickangle=-20, height=340,
            )
            mcol.plotly_chart(fig_m, use_container_width=True)

        st.markdown("### Forecast Table")
        display_future = future_df.copy()
        display_future["Date"] = display_future["Date"].dt.strftime("%Y-%m-%d")
        display_future = display_future.rename(columns={
            "Forecast": "Predicted Population", "Lower": "Lower Bound", "Upper": "Upper Bound"
        })
        display_future[["Predicted Population", "Lower Bound", "Upper Bound"]] = display_future[
            ["Predicted Population", "Lower Bound", "Upper Bound"]
        ].round(1)
        st.dataframe(display_future, use_container_width=True, height=320)
    else:
        st.info("No prediction data available for this selection.")

# ---------------- TAB 3: MODEL INSIGHTS (correlation + feature importance) ----------------
with tab_insights:
    st.markdown("### Correlation Heatmap")
    if not filtered_climate.empty:
        corr_cols = ["Temperature_C", "Humidity_pct", "Rainfall_mm", "WindSpeed_kmh",
                     "Mosquito_Population", "Dengue_Cases"]
        corr = filtered_climate[corr_cols].corr()
        fig_corr = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="Tealrose",
            template=PLOT_TEMPLATE, aspect="auto",
        )
        fig_corr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=480,
            title="Feature Correlation Matrix",
        )
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("No data available to compute correlations.")

    st.markdown("### Feature Importance (Bi-LSTM + Attention)")
    fi_df = pd.DataFrame({
        "Feature": list(FEATURE_IMPORTANCE.keys()),
        "Importance": list(FEATURE_IMPORTANCE.values()),
    }).sort_values("Importance", ascending=True)
    fig_fi = px.bar(
        fi_df, x="Importance", y="Feature", orientation="h",
        template=PLOT_TEMPLATE, color="Importance", color_continuous_scale="Viridis",
        text=fi_df["Importance"].apply(lambda v: f"{v*100:.1f}%"),
    )
    fig_fi.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=380, showlegend=False, xaxis_tickformat=".0%",
        title="Relative Contribution of Climate Features to Forecast",
    )
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown(
        """
        <div class="glass-card">
        <b>Interpretation.</b> The attention mechanism within the Bi-LSTM architecture assigns
        the highest weight to <b>temperature</b> and <b>humidity</b>, consistent with known
        entomological drivers of <i>Aedes</i> mosquito breeding cycles, followed by
        <b>rainfall accumulation</b> which governs available breeding sites. Lagged population
        values capture autoregressive dynamics, while wind speed contributes a smaller,
        dispersal-related effect.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------- TAB 4: OUTBREAK RISK MAP ----------------
with tab_map:
    render_outbreak_risk_map(climate_df)

# ---------------- TAB 5: ML RISK PREDICTION ----------------
with tab_ml:
    st.markdown("### 🤖 Machine-Learning Outbreak Risk Classifier")
    st.markdown(
        "<span style='color:#A9B4C0;'>Trained on the historical Climate_Data sheet to classify "
        "each day/region as <b>High Risk</b> or <b>Not High Risk</b> for a mosquito population "
        "outbreak, based on climate + dengue-case features.</span>",
        unsafe_allow_html=True,
    )

    ml_col_a, ml_col_b = st.columns([1, 5])
    with ml_col_a:
        retrain_clicked = st.button("🔄 Retrain Model", use_container_width=True)
    if retrain_clicked:
        with st.spinner("Running full pipeline: cleaning → encoding → scaling → training → evaluation..."):
            result = run_full_pipeline()
        if result["success"]:
            st.success(f"Retrained successfully. Best model: **{result['best_model_name']}**")
            st.cache_data.clear()
        else:
            st.error(f"Training failed: {result['error']}")

    artifacts = load_artifacts()

    if not artifacts["ok"]:
        st.warning(
            "No trained model found yet. Click **Retrain Model** above to run the full "
            "data-processing + training pipeline for the first time."
        )
        if artifacts["errors"]:
            with st.expander("Details"):
                for err in artifacts["errors"]:
                    st.write(f"- {err}")
    else:
        metrics_df = artifacts["metrics_df"]
        predictions_df = artifacts["predictions_df"]
        cleaned_df_ml = artifacts["cleaned_df"]
        train_df_ml = artifacts["train_df"]
        test_df_ml = artifacts["test_df"]
        model = artifacts["model"]
        model_name = artifacts["model_name"]
        prep = artifacts["prep"]

        best_row = metrics_df.iloc[0]

        # ---- KPI ROW 1: dataset sizes ----
        st.markdown("#### Dataset Overview")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kpi_card("📊", "Total Records", f"{len(cleaned_df_ml):,}")
        with k2:
            kpi_card("🏋️", "Training Records", f"{len(train_df_ml):,}")
        with k3:
            kpi_card("🧪", "Testing Records", f"{len(test_df_ml):,}")
        with k4:
            kpi_card("🏆", "Best Model", model_name)

        # ---- KPI ROW 2: performance metrics ----
        st.markdown("#### Best Model Performance")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            kpi_card("🎯", "Accuracy", f"{best_row['Accuracy']*100:.1f}%")
        with p2:
            kpi_card("🔍", "Precision", f"{best_row['Precision']*100:.1f}%")
        with p3:
            kpi_card("📡", "Recall", f"{best_row['Recall']*100:.1f}%")
        with p4:
            kpi_card("⚖️", "F1 Score", f"{best_row['F1 Score']*100:.1f}%")

        st.markdown("#### Model Comparison")
        st.dataframe(
            metrics_df.style.format({
                "Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1 Score": "{:.3f}",
            }),
            use_container_width=True,
        )

        st.markdown("#### Evaluation Graphs")
        g1, g2, g3 = st.columns(3)
        with g1:
            if artifacts["confusion_matrix.png"]:
                st.image(artifacts["confusion_matrix.png"], use_column_width=True)
        with g2:
            if artifacts["roc_curve.png"]:
                st.image(artifacts["roc_curve.png"], use_column_width=True)
        with g3:
            if artifacts["feature_importance.png"]:
                st.image(artifacts["feature_importance.png"], use_column_width=True)

        st.markdown("---")
        st.markdown("### 🔮 Try a Prediction")
        st.markdown(
            "<span style='color:#A9B4C0;'>Enter climate + case conditions for a hypothetical "
            "day/region and the trained model will estimate the outbreak risk.</span>",
            unsafe_allow_html=True,
        )

        with st.form("manual_prediction_form"):
            f1, f2, f3 = st.columns(3)
            with f1:
                in_country = st.selectbox("Country", sorted(prep["country_options"].keys()), key="ml_country")
                in_state = st.selectbox(
                    "State / Region", sorted(prep["country_options"].get(in_country, [])), key="ml_state"
                )
                in_month = st.selectbox("Month", list(range(1, 13)), index=6, key="ml_month")
            with f2:
                in_temp = st.number_input("Temperature (°C)", min_value=-10.0, max_value=55.0, value=30.0)
                in_hum = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=80.0)
            with f3:
                in_rain = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=15.0)
                in_wind = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=150.0, value=12.0)
            in_dengue = st.number_input("Dengue Cases (reported that day)", min_value=0, max_value=2000, value=150)

            submitted = st.form_submit_button("Predict Outbreak Risk", use_container_width=True)

        if submitted:
            try:
                manual_input = {
                    "Country": in_country, "State": in_state,
                    "Temperature_C": in_temp, "Humidity_pct": in_hum,
                    "Rainfall_mm": in_rain, "WindSpeed_kmh": in_wind,
                    "Dengue_Cases": in_dengue, "Month": in_month,
                }
                X_manual = transform_manual_input(manual_input, prep)
                pred_class = int(model.predict(X_manual)[0])
                pred_proba = float(model.predict_proba(X_manual)[0][1])

                r1, r2 = st.columns([1, 2])
                with r1:
                    level = "High" if pred_class == 1 else "Low"
                    st.markdown(
                        f"""
                        <div class="kpi-card">
                            <div class="kpi-icon">🦟</div>
                            <div class="kpi-label">Predicted Outcome</div>
                            <div style="margin-top:6px;">{risk_pill(level)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with r2:
                    kpi_card("📈", "Prediction Probability (High Risk)", f"{pred_proba*100:.1f}%")

            except Exception as e:
                st.error(f"Prediction failed: {e}")

        st.markdown("#### Sample Test-Set Predictions")
        if predictions_df is not None:
            preview = predictions_df.copy()
            preview["Prediction Probability"] = preview["Prediction Probability"].round(3)
            st.dataframe(preview.head(50), use_container_width=True, height=280)

# ---------------- TAB 6: DATA & EXPORT ----------------
with tab_data:
    st.markdown("### Filtered Climate Data")
    st.dataframe(filtered_climate, use_container_width=True, height=300)

    st.markdown("### Filtered Prediction Data")
    st.dataframe(filtered_pred, use_container_width=True, height=300)

    if custom_df is not None:
        st.markdown("### Uploaded Custom Dataset (Preview)")
        st.dataframe(custom_df.head(50), use_container_width=True, height=280)

    st.markdown("### ⬇️ Download Center")
    d1, d2, d3 = st.columns(3)

    with d1:
        csv_climate = filtered_climate.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Climate CSV", data=csv_climate,
            file_name=f"climate_{sel_country}_{sel_state}.csv", mime="text/csv",
            use_container_width=True,
        )

    with d2:
        csv_pred = filtered_pred.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Forecast CSV", data=csv_pred,
            file_name=f"forecast_{sel_country}_{sel_state}.csv", mime="text/csv",
            use_container_width=True,
        )

    with d3:
        if not filtered_climate.empty:
            kpis_for_pdf = {
                "Average Temperature": f"{avg_temp:.1f} C",
                "Average Humidity": f"{avg_hum:.1f} %",
                "Total Rainfall": f"{total_rain:.0f} mm",
                "Average Wind Speed": f"{avg_wind:.1f} km/h",
                "Latest Mosquito Population": f"{latest_pop:.0f}",
                "Outbreak Risk Level": risk_level,
            }
            pdf_bytes = build_pdf_report(sel_country, sel_state, (start_date, end_date), kpis_for_pdf)
            st.download_button(
                "Download PDF Report", data=pdf_bytes,
                file_name=f"report_{sel_country}_{sel_state}.pdf", mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.button("Download PDF Report", disabled=True, use_container_width=True)

# ------------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-note">
        Mosquito Dashboard · Built with Streamlit · Based on "Bi-Directional LSTM with Attention
        Mechanism for Climate-Driven Mosquito Population Dynamics Forecasting Using NASA POWER
        and WHO Dengue Datasets" · Data shown is synthetically generated for demonstration purposes.
    </div>
    """,
    unsafe_allow_html=True,
)
