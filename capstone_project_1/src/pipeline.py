"""High-level orchestration tying data, models, explanation and scenarios together.

These functions are pure (no Streamlit dependency) so they can be unit-tested
and reused; the app wraps them with caching.
"""
from __future__ import annotations

import pandas as pd

from . import config, features
from .data.build_dataset import Dataset, build_dataset
from .models import evaluate, explain, ml


def get_dataset(refresh: bool = False, seed: int | None = None) -> Dataset:
    return build_dataset(refresh=refresh, seed=seed)


def train_models(history: pd.DataFrame) -> dict[str, ml.LGBMForecaster]:
    return ml.fit_all(history)


def base_forecast(
    models: dict[str, ml.LGBMForecaster],
    history: pd.DataFrame,
    future_exog: pd.DataFrame,
    horizon: int | None = None,
) -> dict[str, pd.DataFrame]:
    horizon = config.FORECAST_HORIZON if horizon is None else horizon
    return ml.recursive_forecast(models, history, future_exog, horizon)


def next_step_features(
    history: pd.DataFrame, future_exog: pd.DataFrame, zone: str
) -> pd.DataFrame:
    """Feature row for the first forecast day (used for SHAP explanation)."""
    date = future_exog.index[0]
    other = features.other_zone(zone)
    return features.recursive_feature_row(
        date,
        future_exog.loc[date],
        zone,
        history[f"price_{zone}"],
        history[f"price_{other}"],
    )


def drivers(
    models: dict[str, ml.LGBMForecaster],
    history: pd.DataFrame,
    future_exog: pd.DataFrame,
    zone: str,
    top_n: int = 5,
) -> pd.DataFrame:
    x_row = next_step_features(history, future_exog, zone)
    return explain.shap_top_drivers(models[zone], x_row, top_n=top_n)


def market_commentary(
    forecast: dict[str, pd.DataFrame],
    history: pd.DataFrame,
    driver_tables: dict[str, pd.DataFrame],
) -> str:
    """Generate an executive-style written market brief from the outputs."""
    no2 = forecast["NO2"]["point"]
    no5 = forecast["NO5"]["point"]
    no2_tom, no5_tom = float(no2.iloc[0]), float(no5.iloc[0])
    spread = no2_tom - no5_tom

    def _trend(series: pd.Series) -> str:
        slope = float(series.iloc[-1] - series.iloc[0])
        if slope > 3:
            return "upward-sloping"
        if slope < -3:
            return "downward-sloping"
        return "broadly flat"

    no2_trend = _trend(no2)
    res_no2 = float(history["reservoir_NO2"].iloc[-1])
    res_norm = float(history["reservoir_NO2"].mean())
    reservoir_note = (
        "below seasonal average" if res_no2 < res_norm else "around seasonal average"
    )
    top = driver_tables["NO2"]["driver"].head(3).tolist()

    lines = [
        f"Day-ahead price for NO2 is forecast at {no2_tom:.1f} EUR/MWh tomorrow "
        f"and NO5 at {no5_tom:.1f} EUR/MWh, an NO2-NO5 spread of {spread:+.1f} EUR/MWh.",
        f"The 7-day NO2 curve is {no2_trend}; reservoir filling in NO2 is "
        f"currently {reservoir_note}.",
        f"Main drivers behind tomorrow's NO2 forecast: {', '.join(top)}.",
    ]

    interpretation = []
    if spread > 5:
        interpretation.append(
            "NO2 carries higher upside risk than NO5 on a widening spread."
        )
    if res_no2 < res_norm and no2_trend == "upward-sloping":
        interpretation.append(
            "Upward price slope with below-normal reservoirs increases the value of "
            "flexible hydropower; consider preserving production capacity."
        )
    interpretation.append("Monitor interconnector flow constraints into NO2.")

    return "  \n".join(lines) + "\n\n**Suggested interpretation:** " + " ".join(
        interpretation
    )
