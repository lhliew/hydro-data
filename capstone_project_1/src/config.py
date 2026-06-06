"""Central configuration: zones, geography, paths, and modelling constants.

Keeping these in one place makes the pipeline reproducible and easy to tweak.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# --- Bidding zones ---------------------------------------------------------
# NO2 = Kristiansand region (southern Norway, strong continental coupling).
# NO5 = Bergen region (western Norway, hydro-dominated, wetter climate).
ZONES = ["NO2", "NO5"]

ZONE_GEO = {
    "NO2": {"name": "Kristiansand", "lat": 58.15, "lon": 8.00},
    "NO5": {"name": "Bergen", "lat": 60.39, "lon": 5.32},
}

# --- Time configuration ----------------------------------------------------
# Length of synthetic/real history to build for training, in days.
HISTORY_DAYS = 365 * 3
# Forecast horizon (7-day-ahead day-ahead price forecast).
FORECAST_HORIZON = 7
# Open-Meteo archive lags real-time by a few days; everything more recent
# is served by the forecast endpoint (which also serves past_days).
ARCHIVE_LAG_DAYS = 6

# --- Modelling -------------------------------------------------------------
RANDOM_SEED = 42
QUANTILES = [0.1, 0.5, 0.9]
# Fraction of the most recent history reserved for walk-forward validation.
VALIDATION_DAYS = 120

# Exogenous driver columns that are "known" (or forecastable) for the future.
# Per-zone columns are suffixed with the zone, shared columns are global.
PER_ZONE_WEATHER = ["temp", "wind", "precip"]
PER_ZONE_DERIVED = ["temp_anom", "reservoir", "load"]
SHARED_DRIVERS = ["de_price", "fuel_price", "flow"]

# Human-readable labels for driver explanation / UI.
DRIVER_LABELS = {
    "de_price": "German day-ahead price",
    "fuel_price": "Fuel/carbon proxy",
    "flow": "Interconnector flow",
    "temp": "Temperature",
    "temp_anom": "Temperature anomaly",
    "wind": "Wind generation proxy",
    "precip": "Precipitation / inflow proxy",
    "reservoir": "Reservoir filling level",
    "load": "Consumption / load",
    "price_lag_1": "Previous-day price",
    "price_lag_7": "Price one week ago",
    "price_roll_7": "7-day average price",
    "price_roll_30": "30-day average price",
    "other_zone_price_lag_1": "Other zone previous-day price",
    "dow_sin": "Day-of-week seasonality",
    "dow_cos": "Day-of-week seasonality",
    "doy_sin": "Annual seasonality",
    "doy_cos": "Annual seasonality",
    "is_weekend": "Weekend effect",
}
