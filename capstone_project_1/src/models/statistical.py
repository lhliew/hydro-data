"""SARIMAX statistical forecaster with exogenous market/weather regressors."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .. import config

# Compact exogenous set (suffixed per zone where applicable) to keep the fit fast.
_PER_ZONE_EXOG = ["temp_anom", "wind", "reservoir", "load"]
_SHARED_EXOG = ["de_price", "fuel_price"]


def _exog(frame: pd.DataFrame, zone: str) -> pd.DataFrame:
    cols = {}
    for base in _PER_ZONE_EXOG:
        cols[base] = frame[f"{base}_{zone}"].to_numpy()
    for base in _SHARED_EXOG:
        cols[base] = frame[base].to_numpy()
    return pd.DataFrame(cols, index=frame.index)


class SarimaxForecaster:
    """Thin wrapper around statsmodels SARIMAX with a graceful fallback."""

    def __init__(self, zone: str):
        self.zone = zone
        self.result = None
        self._exog_mean: pd.Series | None = None

    def fit(self, history: pd.DataFrame) -> "SarimaxForecaster":
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        y = history[f"price_{self.zone}"].astype(float)
        exog = _exog(history, self.zone)
        self._exog_mean = exog.mean()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = SARIMAX(
                    y,
                    exog=exog,
                    order=(1, 1, 1),
                    seasonal_order=(1, 0, 1, 7),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self.result = model.fit(disp=False, maxiter=50)
            except Exception:  # pragma: no cover - numerical fallback
                model = SARIMAX(y, exog=exog, order=(1, 1, 1))
                self.result = model.fit(disp=False, maxiter=50)
        return self

    def forecast(self, future_exog: pd.DataFrame, horizon: int) -> np.ndarray:
        exog = _exog(future_exog, self.zone).iloc[:horizon]
        if len(exog) < horizon:  # pad if the future frame is short
            pad = pd.DataFrame(
                [self._exog_mean] * (horizon - len(exog)),
                columns=exog.columns,
            )
            exog = pd.concat([exog, pad], ignore_index=True)
        pred = self.result.get_forecast(steps=horizon, exog=exog)
        return np.asarray(pred.predicted_mean)
