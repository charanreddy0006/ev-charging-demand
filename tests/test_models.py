"""Unit tests for LightGBM EV charging demand forecasting models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

lightgbm = pytest.importorskip("lightgbm")

from ev_demand.models import (  # noqa: E402
    predict_demand,
    train_and_evaluate_lightgbm,
    train_lightgbm_model,
)


def _sample_panel() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    hours = pd.date_range("2026-12-01T00:00:00Z", periods=240, freq="h", tz="UTC")
    vals = np.array([15.0 + 8.0 * np.sin(2 * np.pi * h.hour / 24.0) for h in hours])
    df = (
        pd.DataFrame(
            {
                "hour": hours,
                "energy_kwh": vals,
                "lag_1h": np.roll(vals, 1),
                "lag_24h": np.roll(vals, 24),
                "hour_sin": [np.sin(2 * np.pi * h.hour / 24.0) for h in hours],
                "hour_cos": [np.cos(2 * np.pi * h.hour / 24.0) for h in hours],
            }
        )
        .iloc[24:]
        .reset_index(drop=True)
    )
    feature_cols = ["lag_1h", "lag_24h", "hour_sin", "hour_cos"]
    return df.iloc[:150].reset_index(drop=True), df.iloc[150:].reset_index(drop=True), feature_cols


def test_train_lightgbm_model_requires_features() -> None:
    train_df, _, _ = _sample_panel()
    with pytest.raises(ValueError, match="feature_cols"):
        train_lightgbm_model(train_df, [])


def test_train_and_evaluate_lightgbm_returns_metrics_and_non_negative_preds() -> None:
    train_df, eval_df, feature_cols = _sample_panel()
    model, preds, metrics = train_and_evaluate_lightgbm(
        train_df,
        eval_df,
        feature_cols,
        params={"n_estimators": 40, "num_leaves": 15},
    )
    assert preds.shape == (len(eval_df),)
    assert (preds >= 0.0).all()
    assert set(metrics.keys()) == {"mae", "rmse"}
    assert metrics["mae"] < 2.0
    assert np.allclose(predict_demand(model, eval_df, feature_cols), preds)
