"""Open-Meteo weather client.

Fetches daily temperature, wind and precipitation for each bidding zone from
the free Open-Meteo API (no API key required), combining the historical
archive endpoint with the forecast endpoint so we get a continuous series
covering both the training history and the next `FORECAST_HORIZON` days.

Results are cached to parquet so the rest of the pipeline runs offline after
the first successful fetch. If the API is unreachable and no cache exists, a
deterministic synthetic weather series is generated as a transparent fallback
(flagged via the ``weather_source`` attribute on the returned frame).
"""
from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd

try:  # requests is optional at import time so tests can run offline
    import requests
except Exception:  # pragma: no cover
    requests = None

from .. import config

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DAILY_VARS = "temperature_2m_mean,wind_speed_10m_max,precipitation_sum"

_RENAME = {
    "temperature_2m_mean": "temp",
    "wind_speed_10m_max": "wind",
    "precipitation_sum": "precip",
}


def _cache_path(zone: str) -> "config.Path":
    return config.DATA_DIR / f"weather_{zone}.parquet"


def _request_json(url: str, params: dict, timeout: int = 20) -> dict | None:
    if requests is None:
        return None
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:  # network/HTTP errors -> graceful fallback
        warnings.warn(f"Open-Meteo request failed ({url}): {exc}")
        return None


def _daily_frame(payload: dict | None) -> pd.DataFrame:
    if not payload or "daily" not in payload:
        return pd.DataFrame()
    daily = payload["daily"]
    frame = pd.DataFrame(daily)
    frame["date"] = pd.to_datetime(frame["time"])
    frame = frame.drop(columns=["time"]).rename(columns=_RENAME)
    return frame.set_index("date")


def _synthetic_weather(lat: float, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Deterministic seasonal weather used only when the API is unavailable."""
    idx = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(int(lat * 1000) % (2**32))
    doy = idx.dayofyear.to_numpy()
    season = np.cos(2 * np.pi * (doy - 15) / 365.25)
    # Colder and slightly windier the further north (higher latitude).
    base_temp = 8.0 - (lat - 58.0) * 1.2
    temp = base_temp + 9.0 * season + rng.normal(0, 2.5, len(idx))
    wind = np.clip(6.0 + 2.0 * (-season) + rng.normal(0, 1.8, len(idx)), 0.2, None)
    precip = np.clip(rng.gamma(1.5, 2.0, len(idx)) * (1.1 - 0.3 * season), 0, None)
    out = pd.DataFrame({"temp": temp, "wind": wind, "precip": precip}, index=idx)
    out.index.name = "date"
    return out


def fetch_zone_weather(zone: str, refresh: bool = False) -> pd.DataFrame:
    """Return a daily weather frame for ``zone`` covering history + horizon.

    Columns: ``temp`` (deg C), ``wind`` (m/s), ``precip`` (mm).
    The frame carries a ``weather_source`` attribute: ``"open-meteo"``,
    ``"cache"`` or ``"synthetic"``.
    """
    geo = config.ZONE_GEO[zone]
    cache = _cache_path(zone)
    today = dt.date.today()
    history_start = today - dt.timedelta(days=config.HISTORY_DAYS)
    horizon_end = today + dt.timedelta(days=config.FORECAST_HORIZON)

    if cache.exists() and not refresh:
        cached = pd.read_parquet(cache)
        # Use the cache if it already reaches into the forecast horizon.
        if cached.index.max() >= pd.Timestamp(today + dt.timedelta(days=1)):
            cached.attrs["weather_source"] = "cache"
            return cached

    archive_end = today - dt.timedelta(days=config.ARCHIVE_LAG_DAYS)
    archive = _daily_frame(
        _request_json(
            ARCHIVE_URL,
            {
                "latitude": geo["lat"],
                "longitude": geo["lon"],
                "start_date": history_start.isoformat(),
                "end_date": archive_end.isoformat(),
                "daily": DAILY_VARS,
                "timezone": "auto",
            },
        )
    )
    forecast = _daily_frame(
        _request_json(
            FORECAST_URL,
            {
                "latitude": geo["lat"],
                "longitude": geo["lon"],
                "daily": DAILY_VARS,
                "past_days": max(config.ARCHIVE_LAG_DAYS + 2, 14),
                "forecast_days": config.FORECAST_HORIZON,
                "timezone": "auto",
            },
        )
    )

    frames = [f for f in (archive, forecast) if not f.empty]
    if frames:
        combined = pd.concat(frames)
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        combined = combined.reindex(
            pd.date_range(history_start, horizon_end, freq="D")
        )
        combined.index.name = "date"
        combined = combined.interpolate().ffill().bfill()
        combined.to_parquet(cache)
        combined.attrs["weather_source"] = "open-meteo"
        return combined

    # Fallback path: cache (even if stale) then synthetic.
    if cache.exists():
        cached = pd.read_parquet(cache)
        cached.attrs["weather_source"] = "cache"
        return cached

    synthetic = _synthetic_weather(geo["lat"], history_start, horizon_end)
    synthetic.attrs["weather_source"] = "synthetic"
    return synthetic


def fetch_all_weather(refresh: bool = False) -> dict[str, pd.DataFrame]:
    return {zone: fetch_zone_weather(zone, refresh=refresh) for zone in config.ZONES}
