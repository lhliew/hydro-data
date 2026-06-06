"""Tests for the what-if scenario engine."""
from __future__ import annotations

from src import config, scenario
from src.models import ml


def test_apply_adjustment_changes_drivers(split):
    _, future_exog = split
    adj = scenario.ScenarioAdjustment(temp_delta=-5.0, wind_mult=0.5, de_price_mult=1.5)
    shocked = scenario.apply_adjustment(future_exog, adj)
    assert (shocked["temp_NO2"] < future_exog["temp_NO2"]).all()
    assert (shocked["wind_NO2"] < future_exog["wind_NO2"]).all()
    assert (shocked["de_price"] > future_exog["de_price"]).all()


def test_cold_low_wind_raises_no2_price(split):
    history, future_exog = split
    models = ml.fit_all(history)
    base = ml.recursive_forecast(models, history, future_exog, config.FORECAST_HORIZON)
    cold = scenario.PRESETS["A: Cold, dry, low wind"]
    scen = scenario.run_scenario(models, history, future_exog, cold)
    # Cold + low wind should not lower NO2 prices on average.
    assert scen["NO2"]["point"].mean() >= base["NO2"]["point"].mean() - 1e-6


def test_scenario_summary_has_spread(split):
    history, future_exog = split
    models = ml.fit_all(history)
    base = ml.recursive_forecast(models, history, future_exog, config.FORECAST_HORIZON)
    scen = scenario.run_scenario(
        models, history, future_exog, scenario.PRESETS["C: German price spike"]
    )
    summary = scenario.scenario_summary(base, scen)
    assert "base_spread" in summary.attrs and "scenario_spread" in summary.attrs
    assert set(summary["zone"]) == set(config.ZONES)
