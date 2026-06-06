"""Feature engineering for per-zone price models.

Builds a leakage-safe feature matrix (all autoregressive features use only
*past* prices) and exposes helpers so the recursive multi-step forecaster can
construct one feature row at a time during roll-out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def other_zone(zone: str) -> str:
    return config.ZONES[1] if zone == config.ZONES[0] else config.ZONES[0]


def feature_columns(zone: str) -> list[str]:
    """Ordered list of feature column names for a given zone."""
    cols: list[str] = []
    for base in config.PER_ZONE_WEATHER + config.PER_ZONE_DERIVED:
        cols.append(base)  # stored un-suffixed in the feature matrix
    cols += list(config.SHARED_DRIVERS)
    cols += ["price_lag_1", "price_lag_7", "price_roll_7", "price_roll_30"]
    cols += ["other_zone_price_lag_1"]
    cols += ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend"]
    return cols


def _calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    dow = index.dayofweek.to_numpy()
    doy = index.dayofyear.to_numpy()
    return pd.DataFrame(
        {
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "is_weekend": (dow >= 5).astype(float),
        },
        index=index,
    )


def make_training_frame(history: pd.DataFrame, zone: str) -> pd.DataFrame:
    """Return a feature matrix + target ``y`` for ``zone`` from the history frame.

    Rows with insufficient lag history are dropped.
    """
    other = other_zone(zone)
    price = history[f"price_{zone}"]
    out = pd.DataFrame(index=history.index)

    # Exogenous drivers (renamed to un-suffixed feature names).
    for base in config.PER_ZONE_WEATHER + config.PER_ZONE_DERIVED:
        out[base] = history[f"{base}_{zone}"].to_numpy()
    for base in config.SHARED_DRIVERS:
        out[base] = history[base].to_numpy()

    # Autoregressive features (past-only to avoid leakage).
    out["price_lag_1"] = price.shift(1)
    out["price_lag_7"] = price.shift(7)
    out["price_roll_7"] = price.shift(1).rolling(7).mean()
    out["price_roll_30"] = price.shift(1).rolling(30).mean()
    out["other_zone_price_lag_1"] = history[f"price_{other}"].shift(1)

    out = out.join(_calendar(history.index))
    out["y"] = price.to_numpy()

    return out.dropna()


def build_xy(history: pd.DataFrame, zone: str) -> tuple[pd.DataFrame, pd.Series]:
    frame = make_training_frame(history, zone)
    cols = feature_columns(zone)
    return frame[cols], frame["y"]


def recursive_feature_row(
    date: pd.Timestamp,
    exog_row: pd.Series,
    zone: str,
    price_hist: pd.Series,
    other_price_hist: pd.Series,
) -> pd.DataFrame:
    """Build a single feature row for ``date`` during recursive forecasting.

    ``price_hist`` / ``other_price_hist`` are price series indexed by date that
    already include any previously predicted steps (but not ``date`` itself).
    ``exog_row`` holds the suffixed driver values for ``date``.
    """
    row: dict[str, float] = {}
    for base in config.PER_ZONE_WEATHER + config.PER_ZONE_DERIVED:
        row[base] = float(exog_row[f"{base}_{zone}"])
    for base in config.SHARED_DRIVERS:
        row[base] = float(exog_row[base])

    def _at(series: pd.Series, lag: int) -> float:
        target = date - pd.Timedelta(days=lag)
        if target in series.index:
            return float(series.loc[target])
        return float(series.iloc[-1]) if len(series) else np.nan

    row["price_lag_1"] = _at(price_hist, 1)
    row["price_lag_7"] = _at(price_hist, 7)
    tail7 = price_hist.iloc[-7:]
    tail30 = price_hist.iloc[-30:]
    row["price_roll_7"] = float(tail7.mean()) if len(tail7) else np.nan
    row["price_roll_30"] = float(tail30.mean()) if len(tail30) else np.nan
    row["other_zone_price_lag_1"] = _at(other_price_hist, 1)

    cal = _calendar(pd.DatetimeIndex([date])).iloc[0]
    for c in ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend"]:
        row[c] = float(cal[c])

    return pd.DataFrame([row], index=[date])[feature_columns(zone)]
