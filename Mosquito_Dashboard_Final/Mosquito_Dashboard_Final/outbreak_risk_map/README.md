# 🗺️ Interactive Outbreak Risk Map — Plotly Module

A drop-in replacement for the "Interactive Outbreak Risk Map" tab in the
AI Dengue Outbreak Prediction Dashboard. Built with **Plotly
`scatter_geo`**, which does not require a Mapbox API key, with
sidebar filters, metric cards, a searchable/sortable summary table, and
CSV/Excel/JSON export.

It is fully self-contained in this folder and does **not** touch any of
your other dashboard tabs.

## Files

| File | Purpose |
|---|---|
| `outbreak_risk_map.py` | The module itself — import `render_outbreak_risk_map()` |
| `geo_cache.json` | Pre-seeded lat/lon cache for the 18 demo regions (India, Brazil, Philippines, Indonesia, Mexico) so the map works instantly with **zero network calls**. New/unknown regions are geocoded live via geopy and appended to this file automatically. |
| `integration_example.py` | Exact before/after diff for your `app.py` (read this first) |
| `requirements_addon.txt` | The one new dependency (`geopy`) to add to your `requirements.txt` |

## Quick start

1. Copy this whole `outbreak_risk_map/` folder into your project root, next
   to `app.py`.
2. `pip install geopy` (or add it to `requirements.txt` — see
   `requirements_addon.txt`).
3. In `app.py`:

   ```python
   from outbreak_risk_map.outbreak_risk_map import render_outbreak_risk_map

   with tab_map:
       render_outbreak_risk_map(climate_df)
   ```

   See `integration_example.py` for the full before/after context.

That's the entire integration — one import, one function call.

## What it expects from your dataframe

`render_outbreak_risk_map(df)` accepts your existing climate/outbreak
dataframe as-is. It recognizes **either** naming convention automatically:

| Canonical name | Also accepted |
|---|---|
| `Temperature` | `Temperature_C` |
| `Humidity` | `Humidity_pct` |
| `Rainfall` | `Rainfall_mm` |
| `Mosquito_Population` | — |
| `Dengue_Cases` | — |
| `Country`, `State` | — |
| `Risk` | *(auto-derived from Mosquito_Population tertiles if absent)* |
| `Latitude`, `Longitude` | *(auto-generated via geopy + cache if absent)* |

If a `Date` column is present, only the latest row per `(Country, State)`
is used — a "current snapshot" per region, matching your existing
dashboard's convention. Pass `date_col=None` to `render_outbreak_risk_map()`
if your dataframe already has exactly one row per region.

## Features implemented (per spec)

- **Map**: `plotly.express.scatter_geo` with a dark geographic background;
  no Mapbox API key is required.
- **Markers**: Red = High risk, Orange = Medium risk, Green = Low risk;
  size scales with `Dengue_Cases`.
- **Hover tooltip**: Country, State, Mosquito Population, Dengue Cases,
  Temperature, Rainfall, Humidity, Risk Level.
- **Interactivity**: zoom, pan, hover, and a "reset axes" button all come
  free from Plotly's mode bar; Streamlit's native chart-expand icon (top
  right of the chart on hover) gives you fullscreen viewing.
- **Sidebar filters**: Country, Risk Level, Minimum Dengue Cases, Minimum
  Mosquito Population — map, cards, and table all update automatically
  since they're recomputed from the same filtered dataframe on every rerun.
- **Legend**: 🔴 High / 🟠 Medium / 🟢 Low pills under the map, plus the
  native Plotly color legend.
- **Metric cards**: Total / High / Medium / Low risk region counts, styled
  as dark glassmorphism cards (`#1e293b` on `#0f172a`, rounded corners,
  subtle hover lift).
- **Regional Risk Summary table**: Country, State, Mosquito Population,
  Dengue Cases, Risk — click any column header to sort, use the search box
  to filter by Country/State, scrolls within a fixed-height panel.
- **Export**: Download CSV / Excel / JSON buttons for the filtered,
  currently-visible table.
- **Automatic geocoding**: any Country/State pair without known
  coordinates is geocoded on first use via `geopy`'s Nominatim service and
  cached to `geo_cache.json`, so subsequent runs never re-geocode it.

## Notes

- Widget keys are all prefixed (`orm_...` by default) so they cannot
  collide with keys already used by your other tabs — you can render this
  more than once per page by passing a different `key_prefix`.
- If `geopy` isn't installed, everything still works for every region
  already in `geo_cache.json`; only genuinely new/unknown regions would be
  skipped (with a warning logged) until `geopy` is installed.
