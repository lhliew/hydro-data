"""Tests for baselines, the LightGBM forecaster and evaluation."""
from __future__ import annotations

import numpy as np

from src import config
from src.models import baselines, evaluate, explain, ml


def test_baselines_return_horizon(market):
    price = market["price_NO2"]
    h = config.FORECAST_HORIZON
    for fn in baselines.BASELINES.values():
        out = fn(price, h)
        assert len(out) == h
        assert np.isfinite(out).all()


def test_lgbm_recursive_forecast_shape(split):
    history, future_exog = split
    models = ml.fit_all(history)
    fc = ml.recursive_forecast(models, history, future_exog, config.FORECAST_HORIZON)
    for z in config.ZONES:
        df = fc[z]
        assert len(df) == config.FORECAST_HORIZON
        assert {"point", "q10", "q50", "q90"}.issubset(df.columns)
        # Quantiles must be monotonically ordered.
        assert (df["q10"] <= df["q90"] + 1e-6).all()


def test_evaluation_includes_all_models(market):
    comparison, selected = evaluate.evaluate_models(market, n_origins=2)
    models_present = set(comparison["model"])
    assert "LightGBM" in models_present
    assert "Seasonal naive" in models_present
    for z in config.ZONES:
        assert z in selected


def test_shap_drivers_rank(split):
    history, future_exog = split
    models = ml.fit_all(history)
    date = future_exog.index[0]
    from src import features

    x_row = features.recursive_feature_row(
        date, future_exog.loc[date], "NO2",
        history["price_NO2"], history["price_NO5"],
    )
    drivers = explain.shap_top_drivers(models["NO2"], x_row, top_n=5)
    assert len(drivers) == 5
    assert "driver" in drivers.columns
