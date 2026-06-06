"""Shared Streamlit helpers: path setup, cached pipeline calls, and plotting."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Make ``src`` importable when Streamlit runs a page directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config, pipeline  # noqa: E402
from src.models import evaluate  # noqa: E402

ZONE_COLOR = {"NO2": "#1f77b4", "NO5": "#d62728"}


@st.cache_data(show_spinner="Building dataset (real weather + synthetic market)...")
def load_dataset(refresh: bool = False):
    ds = pipeline.get_dataset(refresh=refresh)
    return ds.history, ds.future_exog, ds.weather_source


@st.cache_resource(show_spinner="Training forecasting models...")
def load_models(history_key: str):
    history, _, _ = load_dataset()
    return pipeline.train_models(history)


@st.cache_data(show_spinner="Generating base forecast...")
def load_base_forecast(history_key: str):
    history, future_exog, _ = load_dataset()
    models = load_models(history_key)
    fc = pipeline.base_forecast(models, history, future_exog)
    return fc


@st.cache_data(show_spinner="Explaining drivers...")
def load_drivers(history_key: str):
    history, future_exog, _ = load_dataset()
    models = load_models(history_key)
    return {z: pipeline.drivers(models, history, future_exog, z) for z in config.ZONES}


@st.cache_data(show_spinner="Running walk-forward model comparison...")
def load_evaluation(history_key: str):
    history, _, _ = load_dataset()
    comparison, selected = evaluate.evaluate_models(history)
    holdout = evaluate.holdout_forecast(history)
    return comparison, selected, holdout


def history_key(history: pd.DataFrame) -> str:
    """Stable cache key derived from the history span (changes daily)."""
    return f"{history.index.min().date()}_{history.index.max().date()}_{len(history)}"


def forecast_band_figure(
    title: str, history_price: pd.Series, fc: pd.DataFrame, color: str, lookback: int = 60
) -> go.Figure:
    fig = go.Figure()
    recent = history_price.iloc[-lookback:]
    fig.add_trace(
        go.Scatter(
            x=recent.index, y=recent.values, name="History",
            line=dict(color="#888", width=1.5),
        )
    )
    if {"q10", "q90"}.issubset(fc.columns):
        fig.add_trace(
            go.Scatter(
                x=list(fc.index) + list(fc.index[::-1]),
                y=list(fc["q90"]) + list(fc["q10"][::-1]),
                fill="toself", fillcolor="rgba(31,119,180,0.15)",
                line=dict(color="rgba(0,0,0,0)"), name="80% interval", hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=fc.index, y=fc["point"], name="Forecast",
            line=dict(color=color, width=2.5), mode="lines+markers",
        )
    )
    fig.update_layout(
        title=title, yaxis_title="EUR/MWh", xaxis_title="Date",
        margin=dict(l=10, r=10, t=40, b=10), height=360, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig
