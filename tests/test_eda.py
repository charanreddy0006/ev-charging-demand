"""Unit tests for EV charging demand exploratory analysis helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ev_demand.eda import (
    plot_hourly_demand_profile,
    plot_weekday_vs_weekend,
    summarize_hourly_profile,
    summarize_weekday_vs_weekend,
)


def _sample_hourly() -> pd.DataFrame:
    hours = pd.date_range("2026-12-07T00:00:00Z", periods=168, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "station_id": "st_a",
            "hour": hours,
            "energy_kwh": [10.0 + (h.hour % 12) for h in hours],
            "occupancy_minutes": [30.0 if h.hour >= 8 else 5.0 for h in hours],
            "active_sessions": [2 if 8 <= h.hour <= 19 else 0 for h in hours],
        }
    )


def test_summarize_hourly_profile_returns_24_hours() -> None:
    profile = summarize_hourly_profile(_sample_hourly())
    assert len(profile) == 24
    assert list(profile.columns) == [
        "hour_of_day",
        "mean_energy_kwh",
        "peak_energy_kwh",
        "mean_occupancy_minutes",
        "mean_active_sessions",
    ]


def test_summarize_weekday_vs_weekend_splits_both_types() -> None:
    summary = summarize_weekday_vs_weekend(_sample_hourly())
    assert set(summary["day_type"]) == {"weekday", "weekend"}
    assert len(summary) == 48


def test_plots_write_non_empty_png_files(tmp_path: Path) -> None:
    hourly = _sample_hourly()
    p1 = plot_hourly_demand_profile(hourly, tmp_path / "hourly.png")
    p2 = plot_weekday_vs_weekend(hourly, tmp_path / "weekday.png")
    assert p1.exists() and p1.stat().st_size > 0
    assert p2.exists() and p2.stat().st_size > 0


def test_empty_hourly_returns_empty_summary() -> None:
    empty = _sample_hourly().iloc[0:0]
    assert summarize_hourly_profile(empty).empty
    assert summarize_weekday_vs_weekend(empty).empty
