"""Page 3 - Scenario Analysis.

User-adjustable weather / wind / reservoir / German-price assumptions (plus the
five preset scenarios from the brief), showing scenario price curves and the
NO2-NO5 spread impact versus the base case.
"""
from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _shared import (  # noqa: E402
    config,
    history_key,
    load_base_forecast,
    load_dataset,
    load_models,
    ZONE_COLOR,
)
from src import scenario  # noqa: E402

st.set_page_config(page_title="Scenario Analysis", page_icon="🎛️", layout="wide")
st.title("Scenario Analysis")
st.caption("Adjust the forward assumptions and re-run the production forecaster.")

history, future_exog, _ = load_dataset()
key = history_key(history)
models = load_models(key)
base = load_base_forecast(key)

with st.sidebar:
    st.header("Scenario controls")
    preset_name = st.selectbox(
        "Preset scenario", ["Custom"] + list(scenario.PRESETS.keys())
    )
    preset = scenario.PRESETS.get(preset_name)

    temp_delta = st.slider("Temperature shift (degC)", -10.0, 10.0,
                           preset.temp_delta if preset else 0.0, 0.5)
    wind_mult = st.slider("Wind generation multiplier", 0.2, 2.0,
                          preset.wind_mult if preset else 1.0, 0.1)
    reservoir_delta = st.slider("Reservoir level shift", -0.3, 0.3,
                                preset.reservoir_delta if preset else 0.0, 0.05)
    de_price_mult = st.slider("German price multiplier", 0.5, 2.0,
                              preset.de_price_mult if preset else 1.0, 0.1)
    flow_mult = st.slider("Interconnector flow multiplier", 0.0, 2.0,
                          preset.flow_mult if preset else 1.0, 0.1)

adj = scenario.ScenarioAdjustment(
    label=preset_name,
    temp_delta=temp_delta,
    wind_mult=wind_mult,
    reservoir_delta=reservoir_delta,
    de_price_mult=de_price_mult,
    de_price_delta=preset.de_price_delta if preset else 0.0,
    precip_mult=preset.precip_mult if preset else 1.0,
    load_mult=preset.load_mult if preset else 1.0,
    flow_mult=flow_mult,
)

scen = scenario.run_scenario(models, history, future_exog, adj)
summary = scenario.scenario_summary(base, scen)

st.subheader("Scenario vs base case")
mcols = st.columns(len(config.ZONES) + 1)
for col, zone in zip(mcols, config.ZONES):
    row = summary[summary["zone"] == zone].iloc[0]
    col.metric(
        f"{zone} mean forecast",
        f"{row['scenario_mean']:.1f} EUR/MWh",
        f"{row['delta']:+.1f} vs base",
    )
mcols[-1].metric(
    "NO2-NO5 spread",
    f"{summary.attrs['scenario_spread']:.1f} EUR/MWh",
    f"{summary.attrs['scenario_spread'] - summary.attrs['base_spread']:+.1f} vs base",
)

st.subheader("Scenario price curves")
fig_cols = st.columns(len(config.ZONES))
for col, zone in zip(fig_cols, config.ZONES):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=base[zone].index, y=base[zone]["point"], name="Base case",
                   line=dict(color="#888", dash="dash"))
    )
    fig.add_trace(
        go.Scatter(x=scen[zone].index, y=scen[zone]["point"], name="Scenario",
                   line=dict(color=ZONE_COLOR[zone], width=2.5), mode="lines+markers")
    )
    fig.update_layout(
        title=f"{zone}", yaxis_title="EUR/MWh", height=340,
        margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    col.plotly_chart(fig, width="stretch")

st.subheader("NO2-NO5 spread impact")
base_spread = base["NO2"]["point"] - base["NO5"]["point"]
scen_spread = scen["NO2"]["point"] - scen["NO5"]["point"]
spread_fig = go.Figure()
spread_fig.add_trace(go.Scatter(x=base_spread.index, y=base_spread.values,
                                name="Base spread", line=dict(color="#888", dash="dash")))
spread_fig.add_trace(go.Scatter(x=scen_spread.index, y=scen_spread.values,
                                name="Scenario spread", line=dict(color="#2ca02c", width=2.5)))
spread_fig.update_layout(yaxis_title="NO2 - NO5 (EUR/MWh)", height=320,
                         margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                         legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
st.plotly_chart(spread_fig, width="stretch")
