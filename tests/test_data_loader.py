"""Unit tests for raw EV charging session loading and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ev_demand.data_loader import (
    clean_sessions,
    load_and_validate_sessions,
    load_raw_sessions,
    validate_schema,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "session_id": "s1",
                "station_id": "st_a",
                "start_time": "2026-12-01T08:00:00Z",
                "end_time": "2026-12-01T10:00:00Z",
                "energy_kwh": 22.5,
            },
            {
                "session_id": "s1",
                "station_id": "st_a",
                "start_time": "2026-12-01T08:00:00Z",
                "end_time": "2026-12-01T10:00:00Z",
                "energy_kwh": 22.5,
            },
            {
                "session_id": "s2",
                "station_id": "st_b",
                "start_time": "2026-12-01T12:00:00Z",
                "end_time": "2026-12-01T11:00:00Z",
                "energy_kwh": 10.0,
            },
            {
                "session_id": "s3",
                "station_id": "st_b",
                "start_time": "2026-12-01T12:00:00Z",
                "end_time": "2026-12-01T13:00:00Z",
                "energy_kwh": -5.0,
            },
            {
                "session_id": "s4",
                "station_id": "st_c",
                "start_time": None,
                "end_time": "2026-12-01T15:00:00Z",
                "energy_kwh": 15.0,
            },
            {
                "session_id": "s5",
                "station_id": "st_c",
                "start_time": "2026-12-01T14:00:00Z",
                "end_time": "2026-12-01T16:30:00Z",
                "energy_kwh": 45.0,
            },
        ]
    )


def test_validate_schema_raises_on_missing_columns() -> None:
    df = pd.DataFrame({"session_id": ["s1"]})
    with pytest.raises(ValueError, match="Missing required column"):
        validate_schema(df)


def test_clean_sessions_filters_invalid_and_reports_counts() -> None:
    cleaned, report = clean_sessions(_sample_df())
    assert list(cleaned["session_id"]) == ["s1", "s5"]
    assert report.raw_rows == 6
    assert report.valid_rows == 2
    assert report.dropped_nulls == 1
    assert report.dropped_duplicates == 1
    assert report.dropped_invalid_time == 1
    assert report.dropped_invalid_energy == 1
    assert report.total_dropped == 4


def test_load_and_validate_sessions_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "sessions.csv"
    _sample_df().to_csv(csv_path, index=False)

    cleaned, report = load_and_validate_sessions(csv_path)
    assert len(cleaned) == 2
    assert report.valid_rows == 2


def test_load_raw_sessions_unsupported_extension(tmp_path: Path) -> None:
    bad_path = tmp_path / "sessions.txt"
    bad_path.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_raw_sessions(bad_path)
