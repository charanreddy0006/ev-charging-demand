"""Unit tests for EV charging demand feature engineering and splits."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from ev_demand.features import build_feature_table, chronological_split


def _sample_panel() -> pd.DataFrame:
    hours = pd.date_range("2026-12-01T00:00:00Z", periods=48, freq="h", tz="UTC")
    rows = []
    for station, offset in (("st_a", 0.0), ("st_b", 100.0)):
        for i, h in enumerate(hours):
            rows.append({"station_id": station, "hour": h, "energy_kwh": offset + float(i)})
    return pd.DataFrame(rows)


def test_build_feature_table_is_leakage_free_and_station_isolated() -> None:
    feat = build_feature_table(_sample_panel(), lags=(1, 3), rolling_windows=(3,), dropna=True)
    st_a = feat[feat["station_id"] == "st_a"].reset_index(drop=True)
    st_b = feat[feat["station_id"] == "st_b"].reset_index(drop=True)

    assert len(st_a) == 45
    assert math.isclose(st_a.loc[0, "energy_kwh"], 3.0)
    assert math.isclose(st_a.loc[0, "lag_1h"], 2.0)
    assert math.isclose(st_a.loc[0, "lag_3h"], 0.0)
    assert math.isclose(st_a.loc[0, "rolling_mean_3h"], 1.0)

    assert math.isclose(st_b.loc[0, "energy_kwh"], 103.0)
    assert math.isclose(st_b.loc[0, "lag_1h"], 102.0)
    assert math.isclose(st_b.loc[0, "rolling_mean_3h"], 101.0)

    assert {"hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"}.issubset(feat.columns)
    assert (feat["hour_sin"].abs() <= 1.0 + 1e-12).all()


def test_chronological_split_preserves_strict_time_order() -> None:
    feat = build_feature_table(_sample_panel(), lags=(1, 3), rolling_windows=(3,), dropna=True)
    train, val, test = chronological_split(feat, train_frac=0.7, val_frac=0.15)

    assert train["hour"].max() < val["hour"].min()
    assert val["hour"].max() < test["hour"].min()
    assert len(train) + len(val) + len(test) == len(feat)


def test_invalid_fractions_raise_value_error() -> None:
    with pytest.raises(ValueError, match="train_frac"):
        chronological_split(_sample_panel(), train_frac=0.8, val_frac=0.3)
