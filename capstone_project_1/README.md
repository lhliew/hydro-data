# Nordic Power Market Forecasting & Trading Insight Dashboard (MVP)

A focused, end-to-end Python MVP that forecasts **7-day-ahead day-ahead power
prices for NO2 (Kristiansand) and NO5 (Bergen)**, explains the weather and
market drivers behind each forecast, and translates the output into practical
decision support for market operations, trading, and hydropower portfolio risk.

It answers questions like:

> *"What is the expected NO2 and NO5 day-ahead price for the next 7 days, what
> are the main drivers, and what does it imply for hydropower dispatch or
> trading exposure?"*

## What it demonstrates

| Skill | Where it shows up |
| --- | --- |
| Short-term price forecasting | 7-day-ahead NO2/NO5 forecasts (`src/models/ml.py`) |
| Multi-model comparison | Baselines, SARIMAX, LightGBM with walk-forward MAE/RMSE (`src/models/evaluate.py`) |
| Uncertainty quantification | LightGBM quantile bands (q10/q50/q90) |
| Market analysis | Weather, hydrology, load, wind, German price, interconnector drivers |
| Explainability | SHAP / feature importance driver ranking (`src/models/explain.py`) |
| Trading support | NO2-NO5 spread analysis, scenario price risk |
| Hydropower understanding | Reservoir level, inflow proxy, scarcity effect in price model |
| Stakeholder communication | Executive Daily Market Brief with written commentary |
| Python competency | Modular package, tests, caching, reproducible pipeline |

## Data: transparency note (important)

This is a **hybrid** data setup, intentionally honest for a demo:

- **Real weather**: temperature, wind, and precipitation are pulled from the
  free [Open-Meteo API](https://open-meteo.com/) (no API key) for the NO2 and
  NO5 regions, combining the historical archive and forecast endpoints. Results
  are cached to `data/*.parquet` so the app runs offline after the first fetch.
  If the API is unreachable and no cache exists, a deterministic synthetic
  weather series is used as a fallback (flagged in the UI).
- **Synthetic market & hydrology**: prices, reservoir levels, load, German
  price, fuel/carbon proxy, and interconnector flow are **synthetic**. They are
  generated as a *transparent function of the real weather* plus seasonal and
  autoregressive structure (`src/data/synthetic.py`). This keeps the project
  fully reproducible with no paid data subscriptions, while ensuring the ML
  models recover genuine, explainable signal.

For a production version, the synthetic generator would be swapped for real
feeds: Nord Pool prices, ENTSO-E load/generation, and NVE reservoir statistics.

## Architecture

```
Open-Meteo (real weather) ┐
                          ├─> build_dataset ─> features ─> models ─┬─> evaluate (compare + select)
Synthetic market/hydro  ──┘                                        ├─> explain (SHAP drivers)
                                                                   ├─> scenario engine (what-if)
                                                                   └─> Streamlit dashboard (3 pages)
```

## Project structure

```
src/
  config.py              # zones, geography, paths, modelling constants
  data/
    open_meteo.py        # real weather client (+ cache + synthetic fallback)
    synthetic.py         # transparent driver-based market/hydro generator
    build_dataset.py     # join into history + future-exog frames
  features.py            # leakage-safe features + recursive row builder
  models/
    baselines.py         # previous-day / previous-week / seasonal-naive
    statistical.py       # SARIMAX with exogenous regressors
    ml.py                # LightGBM point + quantile, joint recursive forecast
    evaluate.py          # walk-forward comparison + production-model selection
    explain.py           # feature importance + SHAP driver ranking
  scenario.py            # what-if engine (5 presets + sliders)
  pipeline.py            # orchestration + market commentary generator
app/
  Home.py                # Page 1: Daily Market Brief
  pages/1_Forecast_Explorer.py   # Page 2: history, forecast-vs-actual, model comparison
  pages/2_Scenario_Analysis.py   # Page 3: scenario curves + NO2-NO5 spread
tests/                   # pytest suite (runs fully offline)
pyproject.toml           # uv project + dependencies
requirements.txt         # pip fallback
```

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for environment and
dependency management. Install uv (if needed), then sync the environment:

```bash
# install uv (see https://docs.astral.sh/uv/getting-started/installation/)
uv sync --extra dev
```

`uv sync` creates a local `.venv` and installs everything from
`pyproject.toml` / `uv.lock`. No manual virtualenv activation is required --
prefix commands with `uv run`.

> Prefer plain pip? A `requirements.txt` is also provided:
> `python -m venv .venv && pip install -r requirements.txt`.

## Run the dashboard

```bash
uv run streamlit run app/Home.py
```

Then use the sidebar to switch between the three pages:

1. **Daily Market Brief** - NO2/NO5 7-day forecast with confidence bands, key
   drivers, and written market commentary.
2. **Forecast Explorer** - historical prices, forecast-vs-actual on a holdout,
   and the walk-forward model comparison (MAE/RMSE) with the selected model.
3. **Scenario Analysis** - preset (A-E) and slider-driven what-if assumptions,
   scenario price curves, and NO2-NO5 spread impact.

The first load fetches weather and trains the models (cached afterwards).

## Tests

```bash
uv run pytest
```

The suite runs offline (it builds synthetic weather directly, never calling the
network) and covers features, models/evaluation, and the scenario engine.

## Models

- **Baselines**: previous-day, previous-week-same-day, seasonal-naive.
- **Statistical**: SARIMAX `(1,1,1)(1,0,1)7` with exogenous weather/market
  regressors.
- **ML**: LightGBM point forecast (L1 objective) plus quantile models for
  uncertainty bands; the two zones are forecast jointly day-by-day so the
  cross-zone price lag stays consistent during the recursive roll-out.
- **Selection**: best validation MAE under rolling-origin walk-forward
  evaluation (typically LightGBM).

## Scope and next steps

This MVP implements the core three-page experience. Natural extensions:

- Page 4 *Hydropower Portfolio Lens* (water-value / dispatch logic) and Page 5
  *Data & Model Monitoring* (drift, freshness, missing-data checks).
- Real Nord Pool / ENTSO-E / NVE ingestion replacing the synthetic generator.
- Hourly resolution, Docker packaging, and scheduled retraining.
```
