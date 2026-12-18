"""Load and validate raw public EV charging session records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "session_id",
    "station_id",
    "start_time",
    "end_time",
    "energy_kwh",
)

# Physical bounds for sanity-checking public EV charging sessions
MAX_ENERGY_KWH = 500.0
MAX_DURATION_HOURS = 72.0


@dataclass(frozen=True)
class ValidationReport:
    """Summary of raw session validation checks."""

    raw_rows: int
    valid_rows: int
    dropped_nulls: int
    dropped_duplicates: int
    dropped_invalid_time: int
    dropped_invalid_energy: int

    @property
    def total_dropped(self) -> int:
        return self.raw_rows - self.valid_rows


def validate_schema(df: pd.DataFrame) -> None:
    """Verify all required session columns are present."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        msg = f"Missing required column(s): {', '.join(missing)}"
        raise ValueError(msg)


def load_raw_sessions(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet file containing raw EV charging sessions."""
    file_path = Path(path)
    if not file_path.exists():
        msg = f"Session file not found: {file_path}"
        raise FileNotFoundError(msg)

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(file_path)
    else:
        msg = f"Unsupported file format {suffix!r}; expected .csv or .parquet"
        raise ValueError(msg)

    validate_schema(df)
    return df


def clean_sessions(
    df: pd.DataFrame,
    *,
    max_energy_kwh: float = MAX_ENERGY_KWH,
    max_duration_hours: float = MAX_DURATION_HOURS,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate types, deduplicate, and enforce physical bounds on session rows.

    Returns the cleaned DataFrame (sorted by ``start_time`` and ``station_id``)
    together with a :class:`ValidationReport` describing dropped rows.
    """
    validate_schema(df)
    raw_rows = len(df)
    work = df.copy()

    work["start_time"] = pd.to_datetime(work["start_time"], utc=True, errors="coerce")
    work["end_time"] = pd.to_datetime(work["end_time"], utc=True, errors="coerce")
    work["energy_kwh"] = pd.to_numeric(work["energy_kwh"], errors="coerce")

    before_nulls = len(work)
    work = work.dropna(subset=list(REQUIRED_COLUMNS))
    dropped_nulls = before_nulls - len(work)

    before_dups = len(work)
    work = work.drop_duplicates(subset=["session_id"], keep="first")
    dropped_duplicates = before_dups - len(work)

    duration_hours = (work["end_time"] - work["start_time"]).dt.total_seconds() / 3600.0
    valid_time = (duration_hours > 0) & (duration_hours <= max_duration_hours)
    dropped_invalid_time = int((~valid_time).sum())
    work = work.loc[valid_time]

    valid_energy = (work["energy_kwh"] > 0) & (work["energy_kwh"] <= max_energy_kwh)
    dropped_invalid_energy = int((~valid_energy).sum())
    work = work.loc[valid_energy]

    work["station_id"] = work["station_id"].astype(str)
    work["session_id"] = work["session_id"].astype(str)
    work = work.sort_values(["start_time", "station_id", "session_id"]).reset_index(drop=True)

    report = ValidationReport(
        raw_rows=raw_rows,
        valid_rows=len(work),
        dropped_nulls=dropped_nulls,
        dropped_duplicates=dropped_duplicates,
        dropped_invalid_time=dropped_invalid_time,
        dropped_invalid_energy=dropped_invalid_energy,
    )
    return work, report


def load_and_validate_sessions(path: str | Path) -> tuple[pd.DataFrame, ValidationReport]:
    """Convenience helper to load raw sessions and apply schema/physical validation."""
    raw = load_raw_sessions(path)
    return clean_sessions(raw)
