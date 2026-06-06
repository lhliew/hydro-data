"""Assemble the modelling dataset by joining real weather with synthetic market data.

Splits the combined wide frame into the observed *history* (up to today) and
the *future* exogenous drivers (next ``FORECAST_HORIZON`` days), the latter of
which feeds the recursive forecaster.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd

from .. import config
from . import open_meteo, synthetic


@dataclass
class Dataset:
    """Container for the built dataset.

    ``history``: wide frame with prices + drivers up to (and including) today.
    ``future_exog``: wide frame of driver values for the forecast horizon
        (prices are absent here -- they are what we predict).
    ``weather_source``: where the weather came from (open-meteo/cache/synthetic).
    """

    history: pd.DataFrame
    future_exog: pd.DataFrame
    weather_source: str

    @property
    def full(self) -> pd.DataFrame:
        return pd.concat([self.history, self.future_exog])


def build_dataset(refresh: bool = False, seed: int | None = None) -> Dataset:
    weather = open_meteo.fetch_all_weather(refresh=refresh)
    sources = {w.attrs.get("weather_source", "unknown") for w in weather.values()}
    weather_source = "open-meteo" if sources == {"open-meteo"} else "/".join(sorted(sources))

    frame = synthetic.build_market_frame(weather, seed=seed)

    today = pd.Timestamp(dt.date.today())
    price_cols = [f"price_{z}" for z in config.ZONES]

    history = frame.loc[frame.index <= today].copy()
    future = frame.loc[frame.index > today].copy()
    # Future prices are unknown to the forecaster.
    future_exog = future.drop(columns=[c for c in price_cols if c in future.columns])

    return Dataset(history=history, future_exog=future_exog, weather_source=weather_source)
