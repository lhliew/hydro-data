"""Page 2 - Forecast Explorer.

Historical prices, forecast-vs-actual on a holdout window, and the walk-forward
model comparison (MAE/RMSE) with the selected production model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _shared import (  # noqa: E402
    config,
    history_key,
    load_dataset,
    load_evaluation,
    ZONE_COLOR,
)

st.set_page_config(page_title="Forecast Explorer", page_icon="📈", layout="wide")
st.title("Forecast Explorer")

history, _, _ = load_dataset()
key = history_key(history)
comparison, selected, holdout = load_evaluation(key)

st.subheader("Historical day-ahead prices")
lookback = st.slider("History window (days)", 60, len(history), min(365, len(history)), step=30)
hist_fig = go.Figure()
for zone in config.ZONES:
    series = history[f"price_{zone}"].iloc[-lookback:]
    hist_fig.add_trace(
        go.Scatter(x=series.index, y=series.values, name=zone, line=dict(color=ZONE_COLOR[zone]))
    )
hist_fig.update_layout(
    yaxis_title="EUR/MWh", height=360, hovermode="x unified",
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)
st.plotly_chart(hist_fig, width="stretch")

st.subheader("Forecast vs actual (holdout)")
st.caption("Models trained excluding the last 7 days, then forecast that window.")
fa_cols = st.columns(len(config.ZONES))
for col, zone in zip(fa_cols, config.ZONES):
    df = holdout[zone]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=df.index, y=df["actual"], name="Actual",
                   line=dict(color="#222", width=3))
    )
    for model in ["Seasonal naive", "SARIMAX", "LightGBM"]:
        if model in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[model], name=model, mode="lines+markers"))
    fig.update_layout(
        title=f"{zone}", yaxis_title="EUR/MWh", height=340,
        margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    col.plotly_chart(fig, width="stretch")

st.subheader("Model comparison (walk-forward, 7-day-ahead)")
for zone in config.ZONES:
    sub = comparison[comparison["zone"] == zone].copy()
    sub = sub[["model", "MAE", "RMSE", "n_obs"]].round(2).reset_index(drop=True)
    best = selected.get(zone, "-")
    st.markdown(f"**{zone}** — selected production model: `{best}` (lowest validation MAE)")
    bar = px.bar(sub, x="model", y="MAE", color="model", text="MAE")
    bar.update_layout(showlegend=False, height=300, yaxis_title="MAE (EUR/MWh)",
                      margin=dict(l=10, r=10, t=10, b=10))
    c1, c2 = st.columns([1, 1])
    c1.dataframe(sub, width="stretch", hide_index=True)
    c2.plotly_chart(bar, width="stretch")
