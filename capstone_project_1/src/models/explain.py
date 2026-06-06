"""Driver explanation via LightGBM feature importance and SHAP.

Produces the "Top drivers of tomorrow's forecast" list that the Daily Market
Brief presents alongside the numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .ml import LGBMForecaster


def _label(feature: str) -> str:
    return config.DRIVER_LABELS.get(feature, feature)


def feature_importance(model: LGBMForecaster, top_n: int = 10) -> pd.DataFrame:
    booster = model.point
    importance = booster.feature_importances_
    df = pd.DataFrame(
        {
            "feature": model.feature_cols,
            "driver": [_label(f) for f in model.feature_cols],
            "importance": importance,
        }
    )
    df = df.sort_values("importance", ascending=False).head(top_n)
    df["importance_pct"] = 100 * df["importance"] / df["importance"].sum()
    return df.reset_index(drop=True)


def shap_top_drivers(
    model: LGBMForecaster, x_row: pd.DataFrame, top_n: int = 5
) -> pd.DataFrame:
    """Rank drivers of a single forecast by absolute SHAP contribution.

    Falls back to model feature importance if SHAP is unavailable.
    """
    try:
        import shap

        explainer = shap.TreeExplainer(model.point)
        values = explainer.shap_values(x_row)
        contrib = np.asarray(values).reshape(-1)
        df = pd.DataFrame(
            {
                "feature": model.feature_cols,
                "driver": [_label(f) for f in model.feature_cols],
                "value": x_row.iloc[0].to_numpy(),
                "shap": contrib,
            }
        )
        df["abs_shap"] = df["shap"].abs()
        df["direction"] = np.where(df["shap"] >= 0, "raises price", "lowers price")
        df = df.sort_values("abs_shap", ascending=False).head(top_n)
        return df.reset_index(drop=True)
    except Exception:
        fi = feature_importance(model, top_n=top_n)
        fi["shap"] = np.nan
        fi["direction"] = "n/a"
        fi["value"] = np.nan
        return fi
