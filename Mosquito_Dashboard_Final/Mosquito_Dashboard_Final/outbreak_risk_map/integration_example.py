"""
integration_example.py
=======================
This is NOT a file to run — it shows the *exact, minimal* change to make in
your existing `app.py` to swap in the new Interactive Outbreak Risk Map.

Your other tabs (Climate Analysis, Population Forecast, Model Insights,
ML/DL Risk Prediction, Data & Export) are completely untouched.

-----------------------------------------------------------------------
STEP 1 — Add one import near the top of app.py, next to your other
imports (e.g. right below the `from streamlit_folium import st_folium`
line, or instead of it if you no longer need folium anywhere else):
-----------------------------------------------------------------------

    from outbreak_risk_map.outbreak_risk_map import render_outbreak_risk_map

Make sure the `outbreak_risk_map/` folder (this folder) sits at your
project root, next to `app.py`:

    Mosquito_Dashboard/
    ├── app.py
    ├── outbreak_risk_map/          <-- this folder
    │   ├── outbreak_risk_map.py
    │   └── geo_cache.json
    ├── src/
    ├── data/
    └── ...

-----------------------------------------------------------------------
STEP 2 — Replace the body of your existing
    "# ---------------- TAB 4: OUTBREAK RISK MAP ----------------"
    "with tab_map:"
block with a single call:
-----------------------------------------------------------------------

BEFORE (existing folium implementation - ~75 lines):

    # ---------------- TAB 4: OUTBREAK RISK MAP ----------------
    with tab_map:
        st.markdown("### Interactive Outbreak Risk Map")
        ...
        m = folium.Map(...)
        for _, row in latest_by_region.iterrows():
            ...
        st_folium(m, use_container_width=True, height=520)
        st.markdown("### Regional Risk Summary")
        ...

AFTER (new Plotly implementation):

    # ---------------- TAB 4: OUTBREAK RISK MAP ----------------
    with tab_map:
        render_outbreak_risk_map(climate_df)

That's it. `climate_df` is the same dataframe you already load at the top
of app.py via `load_climate_data()` — no changes needed there. The function
internally:
    1. Takes the latest record per (Country, State),
    2. Derives High/Medium/Low `Risk` from Mosquito_Population tertiles
       (same convention as your original map),
    3. Reuses your known region coordinates via the bundled `geo_cache.json`
       (no network calls for the demo dataset), and auto-geocodes + caches
       any new Country/State pair via geopy,
    4. Renders the filters, metric cards, map, legend, table, and export
       buttons described in the requirements.

-----------------------------------------------------------------------
OPTIONAL — if you also want to drop the now-unused `folium` /
`streamlit_folium` imports and the STATE_COORDS dict from app.py, you can,
but it is not required — they simply become unused and won't cause errors
if left in place.
-----------------------------------------------------------------------

-----------------------------------------------------------------------
STEP 3 — Add the one new dependency to your requirements.txt:
-----------------------------------------------------------------------

    geopy==2.4.1

(openpyxl/pandas/plotly/streamlit are already in your existing
requirements.txt, and are all this module needs otherwise.)
"""
