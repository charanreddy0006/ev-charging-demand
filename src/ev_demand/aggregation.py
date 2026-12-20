"""Aggregate irregular EV charging sessions into hourly station-level time series."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

REQUIRED_SESSION_COLUMNS: tuple[str, ...] = (
    "session_id",
    "station_id",
    "start_time",
    "end_time",
    "energy_kwh",
)


@dataclass(frozen=True)
class DataQualityReport:
    """Summary statistics for an aggregated hourly station demand table."""

    total_hours: int
    station_count: int
    non_zero_hours: int
    zero_hours: int
    total_energy_kwh: float
    peak_hourly_energy_kwh: float
    max_active_sessions: int

    @property
    def utilization_rate(self) -> float:
        """Fraction of station-hours with at least one active charging session."""
        if self.total_hours == 0:
            return 0.0
        return self.non_zero_hours / self.total_hours


def aggregate_sessions_hourly(
    sessions: pd.DataFrame,
    *,
    fill_missing_hours: bool = True,
) -> pd.DataFrame:
    """Convert validated EV sessions into hourly station-level load and occupancy.

    Each session's ``energy_kwh`` is allocated proportionally across the hour
    buckets it overlaps, so total energy is conserved to floating-point precision.
    """
    missing = [col for col in REQUIRED_SESSION_COLUMNS if col not in sessions.columns]
    if missing:
        msg = f"Missing required column(s): {', '.join(missing)}"
        raise ValueError(msg)

    columns = [
        "station_id",
        "hour",
        "energy_kwh",
        "occupancy_minutes",
        "active_sessions",
    ]
    if sessions.empty:
        return pd.DataFrame(columns=columns)

    work = sessions.copy()
    work["start_time"] = pd.to_datetime(work["start_time"], utc=True)
    work["end_time"] = pd.to_datetime(work["end_time"], utc=True)
    work["station_id"] = work["station_id"].astype(str)

    records: list[dict[str, object]] = []
    for row in work.itertuples(index=False):
        start = row.start_time
        end = row.end_time
        total_seconds = (end - start).total_seconds()
        if total_seconds <= 0:
            continue

        energy = float(row.energy_kwh)
        current = start.floor("h")
        while current < end:
            bucket_end = current + pd.Timedelta(hours=1)
            overlap_start = max(start, current)
            overlap_end = min(end, bucket_end)
            overlap_seconds = (overlap_end - overlap_start).total_seconds()
            if overlap_seconds > 0:
                fraction = overlap_seconds / total_seconds
                records.append(
                    {
                        "station_id": row.station_id,
                        "hour": current,
                        "energy_kwh": energy * fraction,
                        "occupancy_minutes": overlap_seconds / 60.0,
                        "active_sessions": 1,
                    }
                )
            current = bucket_end

    if not records:
        return pd.DataFrame(columns=columns)

    raw_hourly = pd.DataFrame(records)
    hourly = (
        raw_hourly.groupby(["station_id", "hour"], as_index=False)
        .agg(
            energy_kwh=("energy_kwh", "sum"),
            occupancy_minutes=("occupancy_minutes", "sum"),
            active_sessions=("active_sessions", "sum"),
        )
    )

    if fill_missing_hours:
        global_start = hourly["hour"].min()
        global_end = hourly["hour"].max()
        all_hours = pd.date_range(global_start, global_end, freq="h", tz="UTC")
        stations = sorted(hourly["station_id"].unique())
        grid = pd.MultiIndex.from_product(
            [stations, all_hours],
            names=["station_id", "hour"],
        ).to_frame(index=False)
        hourly = grid.merge(hourly, on=["station_id", "hour"], how="left")
        hourly["energy_kwh"] = hourly["energy_kwh"].fillna(0.0)
        hourly["occupancy_minutes"] = hourly["occupancy_minutes"].fillna(0.0)
        hourly["active_sessions"] = hourly["active_sessions"].fillna(0).astype(int)

    hourly = hourly.sort_values(["station_id", "hour"]).reset_index(drop=True)
    return hourly[columns]


def build_quality_report(hourly: pd.DataFrame) -> DataQualityReport:
    """Compute summary data-quality metrics for an hourly station demand table."""
    if hourly.empty:
        return DataQualityReport(
            total_hours=0,
            station_count=0,
            non_zero_hours=0,
            zero_hours=0,
            total_energy_kwh=0.0,
            peak_hourly_energy_kwh=0.0,
            max_active_sessions=0,
        )

    active_mask = hourly["active_sessions"] > 0
    non_zero = int(active_mask.sum())
    total = len(hourly)
    return DataQualityReport(
        total_hours=total,
        station_count=int(hourly["station_id"].nunique()),
        non_zero_hours=non_zero,
        zero_hours=total - non_zero,
        total_energy_kwh=round(float(hourly["energy_kwh"].sum()), 4),
        peak_hourly_energy_kwh=round(float(hourly["energy_kwh"].max()), 4),
        max_active_sessions=int(hourly["active_sessions"].max()),
    )
