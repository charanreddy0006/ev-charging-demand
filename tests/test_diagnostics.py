"""Unit tests for feature importance and residual diagnostics."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ev_demand.diagnostics import (
    compute_residuals,
    extract_feature_importance,
    find_worst_stations,
    plot_station_residuals,
    summarize_residuals_by_hour,
    summarize_residuals_by_station,
)


def test_extract_feature_importance_from_tree_model() -> None:
    model = SimpleNamespace(feature_importances_=np.array([10.0, 30.0, 60.0]))
    df = extract_feature_importance(model, ["hour", "lag_1", "lag_24"])
    assert list(df["feature"]) == ["lag_24", "lag_1", "hour"]
    assert list(df["rank"]) == [1, 2, 3]
    assert df["share"].sum() == pytest.approx(1.0)
    assert df.iloc[0]["share"] == pytest.approx(0.6)


def test_extract_feature_importance_from_linear_coef_and_top_n() -> None:
    model = SimpleNamespace(coef_=np.array([-2.0, 0.5, 1.5]))
    df = extract_feature_importance(model, ["a", "b", "c"], top_n=2)
    assert list(df["feature"]) == ["a", "c"]
    assert df.iloc[0]["importance"] == pytest.approx(2.0)


def test_extract_feature_importance_invalid_model() -> None:
    with pytest.raises(TypeError, match="feature_importances_"):
        extract_feature_importance(object(), ["a"])


def test_compute_and_summarize_residuals_by_station_and_hour() -> None:
    res = compute_residuals(
        y_true=[10.0, 12.0, 5.0, 8.0],
        y_pred=[14.0, 10.0, 5.0, 9.0],
        station_ids=["S1", "S1", "S2", "S2"],
        hours=[18, 19, 18, 19],
    )
    assert list(res["residual"]) == [4.0, -2.0, 0.0, 1.0]

    by_station = summarize_residuals_by_station(res)
    assert list(by_station["station_id"]) == ["S1", "S2"]
    s1 = by_station.iloc[0]
    assert s1["n_samples"] == 2
    assert s1["mae"] == pytest.approx(3.0)
    assert s1["bias"] == pytest.approx(1.0)
    assert s1["rmse"] == pytest.approx(np.sqrt(10.0))

    worst = find_worst_stations(by_station, n=1, metric="mae")
    assert list(worst["station_id"]) == ["S1"]

    by_hour = summarize_residuals_by_hour(res)
    assert list(by_hour["hour"]) == [18, 19]
    assert by_hour.loc[by_hour["hour"] == 18, "mae"].iloc[0] == pytest.approx(2.0)


def test_plot_station_residuals_creates_png(tmp_path: Path) -> None:
    res = compute_residuals(
        y_true=[10.0, 20.0, 5.0],
        y_pred=[12.0, 15.0, 6.0],
        station_ids=["S1", "S2", "S3"],
    )
    summary = summarize_residuals_by_station(res)
    out = plot_station_residuals(summary, tmp_path / "station_mae.png", top_n=3)
    assert out.exists()
    assert out.stat().st_size > 0
