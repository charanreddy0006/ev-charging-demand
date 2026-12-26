"""Unit tests for naive, seasonal-naive, and Ridge regression baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ev_demand.baselines import (
    evaluate_predictions,
    fit_predict_ridge,
    naive_forecast,
    run_baseline_benchmarks,
    seasonal_naive_forecast,
)


def _sample_df() -> pd.DataFrame:
    hours = pd.date_range("2026-12-01T00:00:00Z", periods=120, freq="h", tz="UTC")
    vals = np.array([10.0 + 5.0 * np.sin(2 * np.pi * h.hour / 24.0) for h in hours])
    return (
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


def test_evaluate_predictions_metrics() -> None:
    metrics = evaluate_predictions([10.0, 20.0], [12.0, 16.0])
    assert np.isclose(metrics["mae"], 3.0)
    assert np.isclose(metrics["rmse"], np.sqrt(10.0))


def test_evaluate_predictions_validation() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_predictions([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="empty"):
        evaluate_predictions([], [])


def test_naive_and_seasonal_naive_forecasts() -> None:
    df = _sample_df()
    assert np.allclose(naive_forecast(df), df["lag_1h"].to_numpy())
    assert np.allclose(seasonal_naive_forecast(df), df["lag_24h"].to_numpy())


def test_fit_predict_ridge_and_benchmarks() -> None:
    df = _sample_df()
    train_df = df.iloc[:60].reset_index(drop=True)
    eval_df = df.iloc[60:].reset_index(drop=True)
    feature_cols = ["lag_1h", "lag_24h", "hour_sin", "hour_cos"]

    _, preds = fit_predict_ridge(train_df, eval_df, feature_cols)
    assert preds.shape == (len(eval_df),)
    assert (preds >= 0.0).all()

    board = run_baseline_benchmarks(train_df, eval_df, feature_cols)
    assert list(board.columns) == ["model", "mae", "rmse"]
    assert set(board["model"]) == {"naive", "seasonal_naive", "ridge"}
    assert board["mae"].is_monotonic_increasing
    assert board.loc[0, "mae"] < 0.05
