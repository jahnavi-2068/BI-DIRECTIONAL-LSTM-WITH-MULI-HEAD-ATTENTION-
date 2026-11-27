"""
outbreak_risk_map.py
=====================
Drop-in "Interactive Outbreak Risk Map" tab for the AI Dengue Outbreak
Prediction Dashboard, built with Plotly (`scatter_geo`) + Streamlit.

This module is self-contained: import `render_outbreak_risk_map()` and call
it inside your existing `with tab_map:` block — nothing else in your
dashboard needs to change.

Features
--------
- API-key-free world map (Plotly `scatter_geo`) with one colored marker
  per region: Red = High risk, Orange = Medium risk, Green = Low risk.
  Marker size scales with `Dengue_Cases`.
- Rich hover tooltip: Country, State, Mosquito Population, Dengue Cases,
  Temperature, Rainfall, Humidity, Risk Level.
- Zoom / pan / hover / reset-axes out of the box (Plotly mode bar);
  Streamlit's native chart "expand" icon provides fullscreen viewing.
- Sidebar filters: Country, Risk Level, Minimum Dengue Cases, Minimum
  Mosquito Population — the map/table update automatically.
- Metric cards: Total / High / Medium / Low risk region counts.
- Regional Risk Summary table (sortable via column headers, searchable via
  a text box, scrollable).
- Export buttons: CSV, Excel, JSON.
- Dark glassmorphism styling (#0f172a background / #1e293b cards).
- Automatic Latitude/Longitude generation via geopy (Nominatim) with local
  JSON caching, for any Country/State pair not already known.

Usage
-----
    from outbreak_risk_map.outbreak_risk_map import render_outbreak_risk_map

    with tab_map:
        render_outbreak_risk_map(climate_df)   # climate_df: your existing dataframe

`climate_df` may use either naming convention:
    Temperature_C / Humidity_pct / Rainfall_mm   (existing dashboard columns)
    Temperature   / Humidity     / Rainfall      (spec column names)
Both are normalized internally. If `Risk` is not already a column, it is
derived from the tertiles of `Mosquito_Population` (Low/Medium/High), the
same convention already used elsewhere in the dashboard. If `Latitude`/
`Longitude` are not present, they are generated automatically per
Country/State using geopy and cached to `geo_cache.json` next to this file.
"""

from __future__ import annotations

import json
import logging
import os
from io import BytesIO
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

logger = logging.getLogger("outbreak_risk_map")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s - %(message)s"))
    logger.addHandler(_h)
logger.setLevel(logging.INFO)

try:
    from geopy.geocoders import Nominatim
    from geopy.extra.rate_limiter import RateLimiter

    GEOPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    GEOPY_AVAILABLE = False
    logger.warning("geopy is not installed - automatic lat/lon lookup for unknown regions will be skipped. "
                    "`pip install geopy` to enable it.")

# ----------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
GEO_CACHE_PATH = os.path.join(MODULE_DIR, "geo_cache.json")

RISK_ORDER = ["High", "Medium", "Low"]
RISK_COLORS = {"High": "#FF3D57", "Medium": "#FFA630", "Low": "#2ECC71"}
RISK_EMOJI = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}

APP_BG = "#0f172a"
CARD_BG = "#1e293b"

# Maps "either naming convention" -> canonical name used throughout this module.
COLUMN_ALIASES = {
    "Rainfall_mm": "Rainfall",
    "Temperature_C": "Temperature",
    "Humidity_pct": "Humidity",
}

REQUIRED_OUTPUT_COLS = [
    "Country", "State", "Latitude", "Longitude",
    "Mosquito_Population", "Dengue_Cases", "Rainfall", "Temperature", "Humidity", "Risk",
]


# ----------------------------------------------------------------------
# GEOCODING (with local JSON cache)
# ----------------------------------------------------------------------
def _load_geo_cache() -> dict:
    if os.path.exists(GEO_CACHE_PATH):
        try:
            with open(GEO_CACHE_PATH, "r") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("Could not read geo cache (%s) - starting fresh.", exc)
    return {}


def _save_geo_cache(cache: dict) -> None:
    try:
        with open(GEO_CACHE_PATH, "w") as f:
            json.dump(cache, f, indent=2)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not write geo cache: %s", exc)


@st.cache_resource(show_spinner=False)
def _get_geocode_fn():
    """Returns a rate-limited geocode() function, or None if geopy isn't
    installed / cannot be initialised (e.g. no network)."""
    if not GEOPY_AVAILABLE:
        return None
    try:
        geolocator = Nominatim(user_agent="dengue_outbreak_dashboard")
        return RateLimiter(geolocator.geocode, min_delay_seconds=1, max_retries=1, error_wait_seconds=2.0)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not initialise geopy geolocator: %s", exc)
        return None


def _geocode_region(country: str, state: str, cache: dict) -> tuple:
    """Look up (lat, lon) for a Country/State pair, using the local cache
    first and falling back to a live geopy lookup for unknown regions."""
    key = f"{country}|{state}"
    if key in cache:
        entry = cache[key]
        return entry.get("lat"), entry.get("lon")

    geocode = _get_geocode_fn()
    if geocode is None:
        return None, None

    try:
        location = geocode(f"{state}, {country}")
        if location is not None:
            cache[key] = {"lat": location.latitude, "lon": location.longitude}
            return location.latitude, location.longitude
    except Exception as exc:  # pragma: no cover
        logger.warning("Geocoding failed for '%s, %s': %s", state, country, exc)
    return None, None


def ensure_lat_lon(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee `Latitude`/`Longitude` columns exist and are populated,
    generating + caching them via geopy for any Country/State pair that
    isn't already known."""
    df = df.copy()
    if "Latitude" not in df.columns:
        df["Latitude"] = None
    if "Longitude" not in df.columns:
        df["Longitude"] = None

    missing_mask = df["Latitude"].isna() | df["Longitude"].isna()
    if not missing_mask.any():
        return df

    cache = _load_geo_cache()
    cache_updated = False

    for idx in df[missing_mask].index:
        country, state = df.at[idx, "Country"], df.at[idx, "State"]
        lat, lon = _geocode_region(country, state, cache)
        if lat is not None and lon is not None:
            df.at[idx, "Latitude"] = lat
            df.at[idx, "Longitude"] = lon
            cache_updated = True

    if cache_updated:
        _save_geo_cache(cache)

    still_missing = df["Latitude"].isna() | df["Longitude"].isna()
    if still_missing.any():
        n = int(still_missing.sum())
        logger.warning("%d region(s) could not be geocoded and will be dropped from the map.", n)
        df = df[~still_missing].reset_index(drop=True)

    return df


# ----------------------------------------------------------------------
# DATA PREPARATION
# ----------------------------------------------------------------------
def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {old: new for old, new in COLUMN_ALIASES.items() if old in df.columns and new not in df.columns}
    return df.rename(columns=rename_map)


def _classify_risk(df: pd.DataFrame, pop_col: str = "Mosquito_Population") -> pd.DataFrame:
    """Derive a `Risk` column (High/Medium/Low) from the tertiles of
    `pop_col`, if one isn't already present in the data."""
    if "Risk" in df.columns:
        return df

    df = df.copy()
    q_low = df[pop_col].quantile(0.33)
    q_high = df[pop_col].quantile(0.66)

    def _classify(v):
        if v >= q_high:
            return "High"
        elif v >= q_low:
            return "Medium"
        return "Low"

    df["Risk"] = df[pop_col].apply(_classify)
    return df


def prepare_regional_data(raw_df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    """Normalize an incoming climate/outbreak dataframe into the exact
    schema the map/table/export need:
        Country, State, Latitude, Longitude, Mosquito_Population,
        Dengue_Cases, Rainfall, Temperature, Humidity, Risk

    If `date_col` is present, only the latest record per (Country, State) is
    kept (a "current snapshot" of each region) — matching the existing
    dashboard's convention. Missing Risk / Latitude / Longitude are
    generated automatically.
    """
    df = _normalize_columns(raw_df)

    if date_col in df.columns:
        df = (
            df.sort_values(date_col)
            .groupby(["Country", "State"], as_index=False)
            .tail(1)
            .reset_index(drop=True)
        )

    df = _classify_risk(df)
    df = ensure_lat_lon(df)

    for col in REQUIRED_OUTPUT_COLS:
        if col not in df.columns:
            df[col] = None

    return df[REQUIRED_OUTPUT_COLS].reset_index(drop=True)


# ----------------------------------------------------------------------
# STYLING
# ----------------------------------------------------------------------
def _inject_css() -> None:
    if st.session_state.get("_orm_css_injected"):
        return
    st.session_state["_orm_css_injected"] = True

    st.markdown(
        f"""
        <style>
        .orm-metric-card {{
            background: {CARD_BG}CC;
            border-radius: 16px;
            padding: 18px 20px;
            border: 1px solid rgba(255,255,255,0.08);
            backdrop-filter: blur(10px);
            box-shadow: 0 4px 24px rgba(0,0,0,0.35);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}
        .orm-metric-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 8px 30px rgba(0,0,0,0.5);
        }}
        .orm-metric-label {{
            font-size: 12px;
            color: #94A3B8;
            letter-spacing: .04em;
            text-transform: uppercase;
        }}
        .orm-metric-value {{
            font-size: 26px;
            font-weight: 700;
            margin-top: 4px;
        }}
        .orm-legend-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: {CARD_BG}AA;
            padding: 6px 14px;
            border-radius: 999px;
            margin-right: 10px;
            font-size: 13px;
            color: #E2E8F0;
            border: 1px solid rgba(255,255,255,0.08);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(label: str, value, color: str = "#F5F7FA") -> None:
    st.markdown(
        f"""
        <div class="orm-metric-card">
            <div class="orm-metric-label">{label}</div>
            <div class="orm-metric-value" style="color:{color};">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# MAIN RENDER FUNCTION
# ----------------------------------------------------------------------
def render_outbreak_risk_map(raw_df: pd.DataFrame, key_prefix: str = "orm", date_col: str = "Date") -> None:
    """Render the complete 'Interactive Outbreak Risk Map' tab.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Your existing climate/outbreak dataframe. Any of the accepted
        column-naming conventions is fine (see module docstring).
    key_prefix : str
        Prefix used for every Streamlit widget key created by this
        function, so it never collides with widget keys elsewhere in your
        dashboard. Change it if you render this tab more than once per page.
    date_col : str
        Name of the date column used to pick the latest snapshot per
        region. Set to None (or a column that doesn't exist) if `raw_df`
        already contains exactly one row per region.
    """
    _inject_css()

    regional_df = prepare_regional_data(raw_df, date_col=date_col or "__none__")

    # ---------------- SIDEBAR FILTERS ----------------
    with st.sidebar:
        st.markdown("---")
        st.markdown("### 🗺️ Outbreak Risk Map Filters")

        countries = sorted(regional_df["Country"].dropna().unique().tolist())
        sel_countries = st.multiselect(
            "Country", countries, default=countries, key=f"{key_prefix}_country"
        )

        sel_risk = st.multiselect(
            "Risk Level", RISK_ORDER, default=RISK_ORDER, key=f"{key_prefix}_risk"
        )

        max_dengue = int(regional_df["Dengue_Cases"].max()) if regional_df["Dengue_Cases"].notna().any() else 0
        min_dengue = st.slider(
            "Minimum Dengue Cases", 0, max(max_dengue, 1), 0, key=f"{key_prefix}_min_dengue"
        )

        max_pop = int(regional_df["Mosquito_Population"].max()) if regional_df["Mosquito_Population"].notna().any() else 0
        min_pop = st.slider(
            "Minimum Mosquito Population", 0, max(max_pop, 1), 0, key=f"{key_prefix}_min_pop"
        )

    filtered = regional_df[
        regional_df["Country"].isin(sel_countries)
        & regional_df["Risk"].isin(sel_risk)
        & (regional_df["Dengue_Cases"].fillna(0) >= min_dengue)
        & (regional_df["Mosquito_Population"].fillna(0) >= min_pop)
    ].reset_index(drop=True)

    # ---------------- METRIC CARDS ----------------
    st.markdown("### 🗺️ Interactive Outbreak Risk Map")
    st.markdown(
        "<span style='color:#94A3B8;'>Live region-level view of mosquito population, dengue "
        "case counts, and derived outbreak risk.</span>",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _metric_card("Total Regions", len(filtered))
    with m2:
        _metric_card("High Risk Regions", int((filtered["Risk"] == "High").sum()), RISK_COLORS["High"])
    with m3:
        _metric_card("Medium Risk Regions", int((filtered["Risk"] == "Medium").sum()), RISK_COLORS["Medium"])
    with m4:
        _metric_card("Low Risk Regions", int((filtered["Risk"] == "Low").sum()), RISK_COLORS["Low"])

    st.markdown("<br>", unsafe_allow_html=True)

    if filtered.empty:
        st.warning("No regions match the current filters. Try widening them in the sidebar.")
        return

    # ---------------- MAP ----------------
    plot_df = filtered.copy()
    plot_df["Region"] = plot_df["State"] + ", " + plot_df["Country"]

    fig = px.scatter_geo(
        plot_df,
        lat="Latitude",
        lon="Longitude",
        color="Risk",
        color_discrete_map=RISK_COLORS,
        category_orders={"Risk": RISK_ORDER},
        size="Dengue_Cases",
        size_max=30,
        hover_name="Region",
        hover_data={
            "Country": True,
            "State": True,
            "Mosquito_Population": ":.0f",
            "Dengue_Cases": True,
            "Temperature": ":.1f",
            "Rainfall": ":.1f",
            "Humidity": ":.1f",
            "Risk": True,
            "Latitude": False,
            "Longitude": False,
            "Region": False,
        },
        projection="natural earth",
    )
    fig.update_traces(marker=dict(opacity=0.85, sizemin=7))
    fig.update_geos(
        center=dict(lat=float(plot_df["Latitude"].mean()), lon=float(plot_df["Longitude"].mean())),
        projection_scale=1.4,
        showland=True,
        landcolor=CARD_BG,
        showocean=True,
        oceancolor=APP_BG,
        showcountries=True,
        countrycolor="#475569",
        showcoastlines=True,
        coastlinecolor="#64748B",
        bgcolor=APP_BG,
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor=APP_BG,
        plot_bgcolor=APP_BG,
        font=dict(color="#E2E8F0"),
        legend=dict(
            title="Risk Level",
            font=dict(color="#E2E8F0"),
            bgcolor="rgba(30,41,59,0.75)",
            bordercolor="rgba(255,255,255,0.08)",
            borderwidth=1,
        ),
        height=560,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": True,
            "scrollZoom": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )

    # ---------------- LEGEND ----------------
    st.markdown(
        f"""
        <div style="margin-top:-8px;margin-bottom:16px;">
            <span class="orm-legend-pill">{RISK_EMOJI['High']} High Risk</span>
            <span class="orm-legend-pill">{RISK_EMOJI['Medium']} Medium Risk</span>
            <span class="orm-legend-pill">{RISK_EMOJI['Low']} Low Risk</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- TABLE ----------------
    st.markdown("### Regional Risk Summary")
    search = st.text_input(
        "🔎 Search by Country or State", key=f"{key_prefix}_search", placeholder="e.g. Brazil, Kerala..."
    )

    table_df = filtered[
        ["Country", "State", "Mosquito_Population", "Dengue_Cases", "Risk"]
    ].sort_values("Mosquito_Population", ascending=False).reset_index(drop=True)

    if search:
        mask = (
            table_df["Country"].str.contains(search, case=False, na=False)
            | table_df["State"].str.contains(search, case=False, na=False)
        )
        table_df = table_df[mask].reset_index(drop=True)

    st.dataframe(table_df, use_container_width=True, height=320)  # column headers are click-to-sort in Streamlit

    # ---------------- EXPORT ----------------
    st.markdown("### ⬇️ Export Regional Data")
    e1, e2, e3 = st.columns(3)

    with e1:
        st.download_button(
            "Download CSV",
            data=table_df.to_csv(index=False).encode("utf-8"),
            file_name="outbreak_risk_regions.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{key_prefix}_dl_csv",
        )

    with e2:
        excel_buffer = BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            table_df.to_excel(writer, index=False, sheet_name="Regional Risk")
        st.download_button(
            "Download Excel",
            data=excel_buffer.getvalue(),
            file_name="outbreak_risk_regions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            key=f"{key_prefix}_dl_xlsx",
        )

    with e3:
        st.download_button(
            "Download JSON",
            data=table_df.to_json(orient="records", indent=2).encode("utf-8"),
            file_name="outbreak_risk_regions.json",
            mime="application/json",
            use_container_width=True,
            key=f"{key_prefix}_dl_json",
        )
