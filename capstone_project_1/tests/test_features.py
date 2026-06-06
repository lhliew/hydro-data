"""Tests for feature engineering."""
from __future__ import annotations

import numpy as np

from src import config, features


def test_feature_columns_stable():
    for zone in config.ZONES:
        cols = features.feature_columns(zone)
        assert len(cols) == len(set(cols))
        assert "price_lag_1" in cols and "other_zone_price_lag_1" in cols


def test_training_frame_no_nan_and_no_leakage(market):
    zone = "NO2"
    X, y = features.build_xy(market, zone)
    assert not X.isna().any().any()
    assert len(X) == len(y)
    # price_lag_1 must equal the actual previous-day price (no leakage).
    price = market[f"price_{zone}"]
    aligned = price.shift(1).reindex(X.index)
    assert np.allclose(X["price_lag_1"].to_numpy(), aligned.to_numpy())


def test_recursive_row_matches_columns(split):
    history, future_exog = split
    zone = "NO2"
    other = features.other_zone(zone)
    date = future_exog.index[0]
    row = features.recursive_feature_row(
        date, future_exog.loc[date], zone,
        history[f"price_{zone}"], history[f"price_{other}"],
    )
    assert list(row.columns) == features.feature_columns(zone)
    assert not row.isna().any().any()
