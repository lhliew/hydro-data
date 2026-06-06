"""Simple, strong baselines for short-term price forecasting.

These set the bar the statistical/ML models must beat and are computed purely
from the historical price series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def previous_day(price: pd.Series, horizon: int) -> np.ndarray:
    """Persist the last observed price across the whole horizon."""
    return np.repeat(float(price.iloc[-1]), horizon)


def previous_week(price: pd.Series, horizon: int) -> np.ndarray:
    """Use the value 7 days earlier for each forecast day (weekly persistence)."""
    preds = []
    for h in range(1, horizon + 1):
        lag_idx = -7 + (h - 1)
        if len(price) >= 7:
            preds.append(float(price.iloc[lag_idx]))
        else:
            preds.append(float(price.iloc[-1]))
    return np.asarray(preds)


def seasonal_naive(price: pd.Series, horizon: int, season: int = 7) -> np.ndarray:
    """Repeat the last full season (default weekly) across the horizon."""
    if len(price) < season:
        return previous_day(price, horizon)
    last_season = price.iloc[-season:].to_numpy()
    return np.array([last_season[(h - 1) % season] for h in range(1, horizon + 1)])


BASELINES = {
    "Previous day": previous_day,
    "Previous week": previous_week,
    "Seasonal naive": seasonal_naive,
}
