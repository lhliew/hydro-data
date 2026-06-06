"""Realistic synthetic market & hydrology generator.

Weather is real (Open-Meteo); everything price/market/hydro related is
synthesised here as a *transparent* function of the weather plus seasonal and
autoregressive structure. Because the price is generated from named drivers,
the downstream ML models recover genuine, explainable signal -- which is the
whole point of the SHAP / feature-importance section of the demo.

This is clearly documented as synthetic in the README. Coefficients are chosen
to reflect qualitative market intuition (cold/dry/low-wind/low-reservoir ->
higher prices; strong German coupling for NO2; more hydro isolation for NO5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def _climatology(series: pd.Series) -> pd.Series:
    """Day-of-year temperature normal, used to compute anomalies."""
    doy = series.index.dayofyear
    clim = series.groupby(doy).transform("mean")
    return clim


def _ar1(n: int, rho: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary AR(1) noise so that price lags carry predictive signal."""
    eps = rng.normal(0, sigma, n)
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + eps[i]
    return out


def _reservoir_curve(index: pd.DatetimeIndex, base: float, rng: np.random.Generator) -> np.ndarray:
    """Seasonal reservoir filling fraction in [0, 1].

    Low before spring snowmelt, filling through summer/autumn, drawn down over
    winter -- shifted by a slow random component so years differ.
    """
    doy = index.dayofyear.to_numpy()
    seasonal = 0.18 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    drift = np.cumsum(rng.normal(0, 0.0015, len(index)))
    drift -= drift.mean()
    level = base + seasonal + drift
    return np.clip(level, 0.05, 0.98)


def build_market_frame(
    weather: dict[str, pd.DataFrame], seed: int | None = None
) -> pd.DataFrame:
    """Assemble the full wide daily modelling frame from weather inputs.

    Returns a single dataframe indexed by date with, per zone:
    ``price_<z>``, ``temp_<z>``, ``wind_<z>``, ``precip_<z>``,
    ``temp_anom_<z>``, ``reservoir_<z>``, ``load_<z>`` and shared columns
    ``de_price``, ``fuel_price``, ``flow``.
    """
    seed = config.RANDOM_SEED if seed is None else seed
    rng = np.random.default_rng(seed)

    # Align all zones on a common date index.
    common = None
    for z in config.ZONES:
        idx = weather[z].index
        common = idx if common is None else common.intersection(idx)
    common = pd.DatetimeIndex(sorted(common))
    n = len(common)

    df = pd.DataFrame(index=common)
    df.index.name = "date"
    doy = common.dayofyear.to_numpy()
    winter = np.cos(2 * np.pi * (doy - 15) / 365.25)  # +1 mid-winter

    # --- Per-zone weather & derived drivers -------------------------------
    for z in config.ZONES:
        w = weather[z].reindex(common).interpolate().ffill().bfill()
        df[f"temp_{z}"] = w["temp"].to_numpy()
        df[f"wind_{z}"] = w["wind"].to_numpy()
        df[f"precip_{z}"] = w["precip"].to_numpy()
        df[f"temp_anom_{z}"] = (w["temp"] - _climatology(w["temp"])).to_numpy()

    # NO5 is wetter / more hydro -> higher baseline reservoir filling.
    df["reservoir_NO2"] = _reservoir_curve(common, base=0.55, rng=rng)
    df["reservoir_NO5"] = _reservoir_curve(common, base=0.68, rng=rng)

    # --- Load: cold + winter + weekday effects ----------------------------
    is_weekend = np.asarray(common.dayofweek >= 5, dtype=float)
    for z in config.ZONES:
        cold = np.clip(-df[f"temp_anom_{z}"].to_numpy(), 0, None)
        base_load = 1.0 if z == "NO2" else 0.7
        df[f"load_{z}"] = (
            base_load
            + 0.10 * winter
            + 0.04 * cold
            - 0.06 * is_weekend
            + rng.normal(0, 0.02, n)
        )

    # --- Shared continental drivers ---------------------------------------
    de_wind = df["wind_NO2"].to_numpy()  # use southern wind as continental proxy
    de_ar = _ar1(n, rho=0.85, sigma=6.0, rng=rng)
    df["de_price"] = (
        85.0
        + 22.0 * winter
        - 3.2 * (de_wind - de_wind.mean())
        + 1.5 * np.clip(-df["temp_anom_NO2"].to_numpy(), 0, None)
        + de_ar
    ).clip(min=1.0)

    fuel_walk = np.cumsum(rng.normal(0, 0.4, n))
    df["fuel_price"] = (30.0 + 5.0 * winter + fuel_walk - fuel_walk.mean()).clip(min=5.0)

    # --- Zone prices: transparent linear combination of drivers -----------
    # Strong German coupling for NO2; NO5 more insulated and reservoir-driven.
    price_ar = {z: _ar1(n, rho=0.7, sigma=3.0, rng=rng) for z in config.ZONES}
    coupling = {"NO2": 0.50, "NO5": 0.42}
    reservoir_w = {"NO2": 16.0, "NO5": 20.0}
    for z in config.ZONES:
        scarcity = (0.6 - df[f"reservoir_{z}"].to_numpy())  # >0 when below ~normal
        price = (
            18.0
            + coupling[z] * df["de_price"].to_numpy()
            + 1.6 * np.clip(-df[f"temp_anom_{z}"].to_numpy(), 0, None)
            - 2.4 * (df[f"wind_{z}"].to_numpy() - df[f"wind_{z}"].mean())
            + reservoir_w[z] * scarcity
            + 14.0 * (df[f"load_{z}"].to_numpy() - df[f"load_{z}"].mean())
            + 0.25 * df["fuel_price"].to_numpy()
            + price_ar[z]
        )
        df[f"price_{z}"] = np.clip(price, -20.0, None)

    # --- Interconnector flow proxy: driven by NO2<->DE price spread --------
    spread_de = df["price_NO2"].to_numpy() - df["de_price"].to_numpy()
    df["flow"] = (-0.6 * spread_de + rng.normal(0, 5.0, n)).round(1)

    return df.round(3)
