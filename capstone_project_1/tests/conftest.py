"""Shared pytest fixtures.

Builds a fully-offline dataset (synthetic weather -> synthetic market) so the
test suite never touches the network.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import open_meteo, synthetic  # noqa: E402


@pytest.fixture(scope="session")
def weather() -> dict[str, pd.DataFrame]:
    start = dt.date(2023, 1, 1)
    end = dt.date(2024, 6, 1)
    return {
        z: open_meteo._synthetic_weather(config.ZONE_GEO[z]["lat"], start, end)
        for z in config.ZONES
    }


@pytest.fixture(scope="session")
def market(weather) -> pd.DataFrame:
    return synthetic.build_market_frame(weather, seed=1)


@pytest.fixture()
def split(market):
    """Return (history, future_exog) with the last horizon days as the future."""
    horizon = config.FORECAST_HORIZON
    history = market.iloc[:-horizon].copy()
    future = market.iloc[-horizon:].copy()
    price_cols = [f"price_{z}" for z in config.ZONES]
    future_exog = future.drop(columns=price_cols)
    return history, future_exog
