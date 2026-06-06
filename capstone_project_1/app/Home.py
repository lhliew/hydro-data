"""Page 1 - Daily Market Brief.

Executive-style summary: NO2/NO5 7-day forecast with confidence bands, the key
weather/market drivers, and a written market commentary with business takeaways.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _shared import (  # noqa: E402
    config,
    forecast_band_figure,
    history_key,
    load_base_forecast,
    load_dataset,
    load_drivers,
    pipeline,
    ZONE_COLOR,
)

st.set_page_config(page_title="Nordic Power Market Brief", page_icon="⚡", layout="wide")

st.title("Nordic Power Market Forecasting")
st.caption(
    "7-day-ahead day-ahead price forecast for NO2 (Kristiansand) and "
    "NO5 (Bergen), with drivers and decision support."
)

history, future_exog, weather_source = load_dataset()
key = history_key(history)
forecast = load_base_forecast(key)
driver_tables = load_drivers(key)

src_note = {
    "open-meteo": "Live Open-Meteo weather.",
    "cache": "Cached Open-Meteo weather.",
    "synthetic": "Synthetic fallback weather (API unavailable).",
}.get(weather_source, f"Weather source: {weather_source}.")
st.info(
    f"Data: {src_note} Market/price/hydro series are synthetic but driven by the "
    "weather (see README).",
    icon="ℹ️",
)

st.header("Daily Market Brief")

cols = st.columns(len(config.ZONES))
for col, zone in zip(cols, config.ZONES):
    fc = forecast[zone]
    tom = float(fc["point"].iloc[0])
    lo, hi = float(fc["q10"].iloc[0]), float(fc["q90"].iloc[0])
    avg7 = float(fc["point"].mean())
    with col:
        st.metric(
            f"{zone} day-ahead (tomorrow)",
            f"{tom:.1f} EUR/MWh",
            help=f"80% interval {lo:.1f} - {hi:.1f}",
        )
        st.caption(f"7-day average: {avg7:.1f} EUR/MWh")

st.subheader("7-day forecast")
fig_cols = st.columns(len(config.ZONES))
for col, zone in zip(fig_cols, config.ZONES):
    with col:
        st.plotly_chart(
            forecast_band_figure(
                f"{zone} price forecast",
                history[f"price_{zone}"],
                forecast[zone],
                ZONE_COLOR[zone],
            ),
            width="stretch",
        )

st.subheader("Key drivers of tomorrow's forecast")
drv_cols = st.columns(len(config.ZONES))
for col, zone in zip(drv_cols, config.ZONES):
    with col:
        st.markdown(f"**{zone}**")
        tbl = driver_tables[zone][["driver", "direction"]].copy()
        tbl.index = range(1, len(tbl) + 1)
        st.table(tbl)

st.subheader("Market commentary")
st.markdown(pipeline.market_commentary(forecast, history, driver_tables))
