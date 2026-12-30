"""Unit tests for quantile forecasting and peak-hour error audit utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ev_demand.quantiles import (
    audit_peak_hour_errors,
    enforce_monotonic_quantiles,
    interval_coverage,
    pinball_loss,
    predict_quantiles,
    quantile_label,
    train_quantile_models,
)


def test_quantile_label_formats_standard_and_fractional() -> None:
    assert quantile_label(0.1) == "p10"
    assert quantile_label(0.5) == "p50"
    assert quantile_label(0.9) == "p90"
    assert quantile_label(0.025) == "p2.5"
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        quantile_label(1.0)


def test_pinball_loss_matches_half_mae_at_median() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 33.0])
    mae = float(np.mean(np.abs(y_true - y_pred)))
    assert pinball_loss(y_true, y_pred, 0.5) == pytest.approx(0.5 * mae)


def test_pinball_loss_penalizes_under_prediction_more_at_p90() -> None:
    under = pinball_loss([10.0], [8.0], 0.9)
    over = pinball_loss([10.0], [12.0], 0.9)
    assert under == pytest.approx(1.8)
    assert over == pytest.approx(0.2)
    assert under > over


def test_interval_coverage_inclusive_bounds() -> None:
    y_true = [1.0, 2.0, 5.0, 10.0]
    lower = [1.0, 3.0, 4.0, 5.0]
    upper = [2.0, 4.0, 6.0, 10.0]
    assert interval_coverage(y_true, lower, upper) == pytest.approx(0.75)


def test_enforce_monotonic_quantiles_fixes_crossing() -> None:
    raw = pd.DataFrame(
        {
            "p10": [5.0, 1.0],
            "p50": [3.0, 4.0],
            "p90": [2.0, 3.0],
        }
    )
    fixed = enforce_monotonic_quantiles(raw)
    assert list(fixed["p10"]) == [2.0, 1.0]
    assert list(fixed["p50"]) == [3.0, 3.0]
    assert list(fixed["p90"]) == [5.0, 4.0]


def test_audit_peak_hour_errors_segments_correctly() -> None:
    y_true = pd.Series([10.0, 20.0, 5.0, 8.0])
    preds = pd.DataFrame(
        {
            "p10": [8.0, 15.0, 4.0, 7.0],
            "p50": [11.0, 18.0, 5.0, 9.0],
            "p90": [13.0, 19.0, 6.0, 10.0],
        }
    )
    hours = pd.Series([17, 19, 3, 10])
    report = audit_peak_hour_errors(y_true, preds, hours)
    assert list(report["segment"]) == ["overall", "peak", "off_peak"]

    peak = report.loc[report["segment"] == "peak"].iloc[0]
    assert peak["n_samples"] == 2
    assert peak["mae"] == pytest.approx(1.5)
    assert peak["bias"] == pytest.approx(-0.5)
    assert peak["coverage_p10_p90"] == pytest.approx(0.5)

    off_peak = report.loc[report["segment"] == "off_peak"].iloc[0]
    assert off_peak["n_samples"] == 2
    assert off_peak["coverage_p10_p90"] == pytest.approx(1.0)


def test_train_and_predict_quantiles_with_lightgbm() -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"hour": np.tile(np.arange(24), 5), "lag_1": rng.normal(10, 2, 120)})
    y = pd.Series(np.maximum(0.0, 0.5 * X["hour"] + X["lag_1"] + rng.normal(0, 1, 120)))

    models = train_quantile_models(
        X.iloc[:90],
        y.iloc[:90],
        params={"n_estimators": 20, "min_child_samples": 5},
        X_val=X.iloc[90:],
        y_val=y.iloc[90:],
    )
    preds = predict_quantiles(models, X.iloc[90:])
    assert list(preds.columns) == ["p10", "p50", "p90"]
    assert (preds["p10"] >= 0.0).all()
    assert (preds["p10"] <= preds["p50"]).all()
    assert (preds["p50"] <= preds["p90"]).all()"""Unit tests for quantile forecasting and peak-hour error audit utilities."""
