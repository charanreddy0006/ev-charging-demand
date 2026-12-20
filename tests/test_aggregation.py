"""Unit tests for hourly EV charging demand aggregation."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from ev_demand.aggregation import aggregate_sessions_hourly, build_quality_report


def _sample_sessions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "session_id": "s1",
                "station_id": "st_a",
                "start_time": "2026-12-01T08:30:00Z",
                "end_time": "2026-12-01T10:30:00Z",
                "energy_kwh": 20.0,
            },
            {
                "session_id": "s2",
                "station_id": "st_a",
                "start_time": "2026-12-01T09:00:00Z",
                "end_time": "2026-12-01T09:30:00Z",
                "energy_kwh": 10.0,
            },
            {
                "session_id": "s3",
                "station_id": "st_b",
                "start_time": "2026-12-01T12:00:00Z",
                "end_time": "2026-12-01T13:00:00Z",
                "energy_kwh": 15.0,
            },
        ]
    )


def test_aggregate_conserves_energy_and_fills_hours() -> None:
    hourly = aggregate_sessions_hourly(_sample_sessions())
    assert len(hourly) == 10
    assert math.isclose(hourly["energy_kwh"].sum(), 45.0, rel_tol=1e-9)

    st_a = hourly[hourly["station_id"] == "st_a"].reset_index(drop=True)
    assert math.isclose(st_a.loc[0, "energy_kwh"], 5.0)
    assert math.isclose(st_a.loc[1, "energy_kwh"], 20.0)
    assert math.isclose(st_a.loc[2, "energy_kwh"], 5.0)
    assert st_a.loc[1, "active_sessions"] == 2
    assert math.isclose(st_a.loc[1, "occupancy_minutes"], 90.0)
    assert st_a.loc[3, "energy_kwh"] == 0.0


def test_build_quality_report_summary() -> None:
    hourly = aggregate_sessions_hourly(_sample_sessions())
    report = build_quality_report(hourly)
    assert report.total_hours == 10
    assert report.station_count == 2
    assert report.non_zero_hours == 4
    assert report.zero_hours == 6
    assert report.total_energy_kwh == 45.0
    assert report.peak_hourly_energy_kwh == 20.0
    assert report.max_active_sessions == 2
    assert math.isclose(report.utilization_rate, 0.4)


def test_empty_sessions_returns_empty_hourly_and_zero_report() -> None:
    empty = _sample_sessions().iloc[0:0]
    hourly = aggregate_sessions_hourly(empty)
    assert hourly.empty
    report = build_quality_report(hourly)
    assert report.total_hours == 0
    assert report.utilization_rate == 0.0


def test_missing_columns_raises() -> None:
    with pytest.raises(ValueError, match="Missing required column"):
        aggregate_sessions_hourly(pd.DataFrame({"session_id": ["s1"]}))
