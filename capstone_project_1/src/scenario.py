"""What-if scenario engine.

Applies user (or preset) adjustments to the future driver assumptions and
re-runs the production LightGBM forecaster, turning a pure forecast into
business-relevant decision support (price-risk under alternative conditions).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .models import ml


@dataclass
class ScenarioAdjustment:
    """Multiplicative / additive shocks applied to future driver assumptions."""

    label: str = "Custom"
    temp_delta: float = 0.0          # degrees C added to temperature
    wind_mult: float = 1.0           # scales wind generation proxy
    precip_mult: float = 1.0         # scales precipitation / inflow proxy
    reservoir_delta: float = 0.0     # absolute change to reservoir fraction
    de_price_mult: float = 1.0       # scales German day-ahead price
    de_price_delta: float = 0.0      # additive shock to German price
    load_mult: float = 1.0           # scales consumption / load
    flow_mult: float = 1.0           # scales interconnector flow (constraint)


PRESETS: dict[str, ScenarioAdjustment] = {
    "A: Cold, dry, low wind": ScenarioAdjustment(
        label="A: Cold, dry, low wind",
        temp_delta=-6.0, wind_mult=0.5, precip_mult=0.4,
    ),
    "B: Warm, wet, high wind": ScenarioAdjustment(
        label="B: Warm, wet, high wind",
        temp_delta=5.0, wind_mult=1.6, precip_mult=1.8,
    ),
    "C: German price spike": ScenarioAdjustment(
        label="C: German price spike", de_price_mult=1.5, de_price_delta=15.0,
    ),
    "D: Reservoir scarcity": ScenarioAdjustment(
        label="D: Reservoir scarcity", reservoir_delta=-0.2,
    ),
    "E: Interconnector constraint": ScenarioAdjustment(
        label="E: Interconnector constraint", flow_mult=0.2,
    ),
}


def apply_adjustment(
    future_exog: pd.DataFrame, adj: ScenarioAdjustment
) -> pd.DataFrame:
    """Return a copy of the future driver frame with the scenario shocks applied."""
    out = future_exog.copy()
    for z in config.ZONES:
        out[f"temp_{z}"] = out[f"temp_{z}"] + adj.temp_delta
        out[f"temp_anom_{z}"] = out[f"temp_anom_{z}"] + adj.temp_delta
        out[f"wind_{z}"] = out[f"wind_{z}"] * adj.wind_mult
        out[f"precip_{z}"] = out[f"precip_{z}"] * adj.precip_mult
        out[f"reservoir_{z}"] = np.clip(
            out[f"reservoir_{z}"] + adj.reservoir_delta, 0.02, 1.0
        )
        out[f"load_{z}"] = out[f"load_{z}"] * adj.load_mult
    out["de_price"] = (out["de_price"] * adj.de_price_mult + adj.de_price_delta).clip(
        lower=1.0
    )
    out["flow"] = out["flow"] * adj.flow_mult
    return out


def run_scenario(
    models: dict[str, ml.LGBMForecaster],
    history: pd.DataFrame,
    future_exog: pd.DataFrame,
    adj: ScenarioAdjustment,
    horizon: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Forecast each zone under a scenario. Returns ``{zone: forecast_df}``."""
    horizon = config.FORECAST_HORIZON if horizon is None else horizon
    shocked = apply_adjustment(future_exog, adj)
    return ml.recursive_forecast(models, history, shocked, horizon)


def scenario_summary(
    base: dict[str, pd.DataFrame], scen: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Compare base vs scenario mean forecast and NO2-NO5 spread per zone."""
    rows = []
    for z in config.ZONES:
        base_mean = float(base[z]["point"].mean())
        scen_mean = float(scen[z]["point"].mean())
        rows.append(
            {
                "zone": z,
                "base_mean": round(base_mean, 1),
                "scenario_mean": round(scen_mean, 1),
                "delta": round(scen_mean - base_mean, 1),
            }
        )
    df = pd.DataFrame(rows)
    base_spread = base["NO2"]["point"] - base["NO5"]["point"]
    scen_spread = scen["NO2"]["point"] - scen["NO5"]["point"]
    df.attrs["base_spread"] = round(float(base_spread.mean()), 1)
    df.attrs["scenario_spread"] = round(float(scen_spread.mean()), 1)
    return df
