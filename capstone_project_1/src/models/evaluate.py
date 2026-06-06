"""Walk-forward model comparison and production-model selection.

Uses rolling-origin evaluation over the most recent ``VALIDATION_DAYS`` so the
comparison reflects genuine out-of-sample, multi-step (7-day) performance --
the way a real short-term price desk would judge a model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from . import baselines, ml, statistical


def mae(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - pred)))


def rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def exog_frame(history: pd.DataFrame) -> pd.DataFrame:
    """All driver columns (everything except the price targets)."""
    price_cols = [f"price_{z}" for z in config.ZONES]
    return history.drop(columns=[c for c in price_cols if c in history.columns])


def _origins(history: pd.DataFrame, horizon: int, n_origins: int) -> list[pd.Timestamp]:
    val_start = history.index[-config.VALIDATION_DAYS]
    candidates = history.index[
        (history.index >= val_start) & (history.index <= history.index[-horizon])
    ]
    if len(candidates) <= n_origins:
        return list(candidates)
    step = max(1, len(candidates) // n_origins)
    return list(candidates[::step][:n_origins])


def evaluate_models(
    history: pd.DataFrame, horizon: int | None = None, n_origins: int = 6
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return a tidy comparison frame and the selected production model per zone."""
    horizon = config.FORECAST_HORIZON if horizon is None else horizon
    origins = _origins(history, horizon, n_origins)

    # Accumulate absolute & squared errors per (zone, model).
    errors: dict[tuple[str, str], list[np.ndarray]] = {}

    def _record(zone: str, model: str, actual: np.ndarray, pred: np.ndarray):
        errors.setdefault((zone, model), []).append(np.column_stack([actual, pred]))

    for origin in origins:
        train = history.loc[history.index <= origin]
        window = history.loc[history.index > origin].iloc[:horizon]
        if len(window) < horizon:
            continue
        future_exog = exog_frame(window)

        # Baselines + SARIMAX (per zone).
        for z in config.ZONES:
            actual = window[f"price_{z}"].to_numpy()
            train_price = train[f"price_{z}"]
            for name, fn in baselines.BASELINES.items():
                _record(z, name, actual, fn(train_price, horizon))
            try:
                sarimax = statistical.SarimaxForecaster(z).fit(train)
                _record(z, "SARIMAX", actual, sarimax.forecast(future_exog, horizon))
            except Exception:
                pass

        # LightGBM (jointly across zones).
        lgbm_models = ml.fit_all(train)
        lgbm_fc = ml.recursive_forecast(lgbm_models, train, future_exog, horizon)
        for z in config.ZONES:
            actual = window[f"price_{z}"].to_numpy()
            _record(z, "LightGBM", actual, lgbm_fc[z]["point"].to_numpy())

    rows = []
    for (zone, model), chunks in errors.items():
        stacked = np.vstack(chunks)
        rows.append(
            {
                "zone": zone,
                "model": model,
                "MAE": mae(stacked[:, 0], stacked[:, 1]),
                "RMSE": rmse(stacked[:, 0], stacked[:, 1]),
                "n_obs": len(stacked),
            }
        )
    comparison = pd.DataFrame(rows).sort_values(["zone", "MAE"]).reset_index(drop=True)

    selected = {}
    for z in config.ZONES:
        sub = comparison[comparison["zone"] == z]
        if not sub.empty:
            selected[z] = sub.iloc[0]["model"]
    return comparison, selected


def holdout_forecast(
    history: pd.DataFrame, horizon: int | None = None
) -> dict[str, pd.DataFrame]:
    """Forecast-vs-actual on the final ``horizon`` window for the Explorer page."""
    horizon = config.FORECAST_HORIZON if horizon is None else horizon
    train = history.iloc[:-horizon]
    window = history.iloc[-horizon:]
    future_exog = exog_frame(window)

    lgbm_models = ml.fit_all(train)
    lgbm_fc = ml.recursive_forecast(lgbm_models, train, future_exog, horizon)

    out = {}
    for z in config.ZONES:
        df = pd.DataFrame(index=window.index)
        df["actual"] = window[f"price_{z}"].to_numpy()
        train_price = train[f"price_{z}"]
        for name, fn in baselines.BASELINES.items():
            df[name] = fn(train_price, horizon)
        try:
            sarimax = statistical.SarimaxForecaster(z).fit(train)
            df["SARIMAX"] = sarimax.forecast(future_exog, horizon)
        except Exception:
            pass
        df["LightGBM"] = lgbm_fc[z]["point"].to_numpy()
        out[z] = df
    return out
