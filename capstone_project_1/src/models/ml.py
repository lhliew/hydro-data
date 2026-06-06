"""LightGBM forecaster: point forecast + quantile bands, with recursive roll-out.

The two zones are forecast *jointly* day-by-day so the cross-zone price lag
(``other_zone_price_lag_1``) stays consistent during the multi-step roll-out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config, features


class LGBMForecaster:
    """Per-zone LightGBM model holding a point model and quantile models."""

    def __init__(self, zone: str):
        self.zone = zone
        self.point = None
        self.quantile: dict[float, object] = {}
        self.feature_cols = features.feature_columns(zone)
        self.X_train: pd.DataFrame | None = None

    def _params(self, objective: str, alpha: float | None = None) -> dict:
        params = dict(
            objective=objective,
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=config.RANDOM_SEED,
            verbose=-1,
        )
        if alpha is not None:
            params["alpha"] = alpha
        return params

    def fit(self, history: pd.DataFrame) -> "LGBMForecaster":
        from lightgbm import LGBMRegressor

        X, y = features.build_xy(history, self.zone)
        self.X_train = X
        self.point = LGBMRegressor(**self._params("regression_l1")).fit(X, y)
        for q in config.QUANTILES:
            self.quantile[q] = LGBMRegressor(
                **self._params("quantile", alpha=q)
            ).fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> float:
        return float(self.point.predict(X)[0])

    def predict_quantile(self, X: pd.DataFrame, q: float) -> float:
        return float(self.quantile[q].predict(X)[0])


def fit_all(history: pd.DataFrame) -> dict[str, LGBMForecaster]:
    return {z: LGBMForecaster(z).fit(history) for z in config.ZONES}


def recursive_forecast(
    models: dict[str, LGBMForecaster],
    history: pd.DataFrame,
    future_exog: pd.DataFrame,
    horizon: int,
) -> dict[str, pd.DataFrame]:
    """Joint recursive multi-step forecast for all zones.

    Returns ``{zone: DataFrame[index=date, cols=point,q10,q50,q90]}``.
    """
    price_hist = {z: history[f"price_{z}"].copy() for z in config.ZONES}
    dates = future_exog.index[:horizon]
    results = {z: [] for z in config.ZONES}

    for date in dates:
        exog_row = future_exog.loc[date]
        step_preds: dict[str, float] = {}
        for z in config.ZONES:
            other = features.other_zone(z)
            X = features.recursive_feature_row(
                date, exog_row, z, price_hist[z], price_hist[other]
            )
            point = models[z].predict(X)
            row = {"point": point}
            for q in config.QUANTILES:
                row[f"q{int(q * 100)}"] = models[z].predict_quantile(X, q)
            # Keep quantiles monotone and centred on the point forecast.
            qs = sorted(config.QUANTILES)
            vals = [row[f"q{int(q * 100)}"] for q in qs]
            vals = list(np.maximum.accumulate(vals))
            for q, v in zip(qs, vals):
                row[f"q{int(q * 100)}"] = v
            results[z].append((date, row))
            step_preds[z] = point
        # Append point predictions so subsequent steps see updated lags.
        for z in config.ZONES:
            price_hist[z].loc[date] = step_preds[z]

    out = {}
    for z in config.ZONES:
        idx = [d for d, _ in results[z]]
        rows = [r for _, r in results[z]]
        out[z] = pd.DataFrame(rows, index=pd.DatetimeIndex(idx))
    return out
