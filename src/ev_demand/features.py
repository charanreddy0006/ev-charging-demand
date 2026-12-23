"""Leakage-free calendar, lag, rolling features and chronological splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_LAGS: tuple[int, ...] = (1, 24, 168)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (24,)


def add_calendar_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and cyclical time encodings from the UTC ``hour`` column."""
    work = hourly.copy()
    work["hour"] = pd.to_datetime(work["hour"], utc=True)

    hour_of_day = work["hour"].dt.hour
    day_of_week = work["hour"].dt.dayofweek

    work["hour_of_day"] = hour_of_day
    work["day_of_week"] = day_of_week
    work["is_weekend"] = (day_of_week >= 5).astype(int)
    work["hour_sin"] = np.sin(2.0 * np.pi * hour_of_day / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * hour_of_day / 24.0)
    work["dow_sin"] = np.sin(2.0 * np.pi * day_of_week / 7.0)
    work["dow_cos"] = np.cos(2.0 * np.pi * day_of_week / 7.0)
    return work


def add_lag_and_rolling_features(
    hourly: pd.DataFrame,
    *,
    target_col: str = "energy_kwh",
    lags: tuple[int, ...] = DEFAULT_LAGS,
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
) -> pd.DataFrame:
    """Add leakage-free per-station lag and shifted rolling statistics.

    Rolling windows are computed on ``target_col`` shifted by 1 hour so the
    current hour's target value never leaks into its own input features.
    """
    work = hourly.sort_values(["station_id", "hour"]).copy()
    grouped = work.groupby("station_id", sort=False)[target_col]

    for lag in lags:
        if lag <= 0:
            msg = f"Lag must be positive, got {lag}"
            raise ValueError(msg)
        work[f"lag_{lag}h"] = grouped.shift(lag)

    shifted = grouped.shift(1)
    for window in rolling_windows:
        if window <= 0:
            msg = f"Rolling window must be positive, got {window}"
            raise ValueError(msg)
        roller = shifted.groupby(work["station_id"], sort=False).rolling(
            window=window, min_periods=window
        )
        work[f"rolling_mean_{window}h"] = roller.mean().reset_index(level=0, drop=True)
        work[f"rolling_std_{window}h"] = roller.std(ddof=0).reset_index(level=0, drop=True)

    return work.reset_index(drop=True)


def build_feature_table(
    hourly: pd.DataFrame,
    *,
    target_col: str = "energy_kwh",
    lags: tuple[int, ...] = DEFAULT_LAGS,
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
    dropna: bool = True,
) -> pd.DataFrame:
    """Build the full feature table combining calendar, lag, and rolling features."""
    if hourly.empty:
        return hourly.copy()

    featured = add_calendar_features(hourly)
    featured = add_lag_and_rolling_features(
        featured,
        target_col=target_col,
        lags=lags,
        rolling_windows=rolling_windows,
    )
    if dropna:
        feature_cols = [
            *(f"lag_{lag}h" for lag in lags),
            *(f"rolling_mean_{w}h" for w in rolling_windows),
            *(f"rolling_std_{w}h" for w in rolling_windows),
        ]
        featured = featured.dropna(subset=feature_cols).reset_index(drop=True)
    return featured


def chronological_split(
    df: pd.DataFrame,
    *,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a panel time series strictly by unique UTC hour into train/val/test.

    Splitting on sorted unique timestamps guarantees all stations share the same
    time cutoffs and prevents future timestamps from leaking into training.
    """
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        msg = "train_frac and val_frac must be in (0, 1) with train_frac + val_frac < 1"
        raise ValueError(msg)

    work = df.copy()
    work["hour"] = pd.to_datetime(work["hour"], utc=True)
    unique_hours = np.sort(work["hour"].unique())
    n_hours = len(unique_hours)
    if n_hours < 3:
        msg = f"Need at least 3 unique timestamps to split, got {n_hours}"
        raise ValueError(msg)

    train_cut = max(1, int(n_hours * train_frac))
    val_cut = max(train_cut + 1, int(n_hours * (train_frac + val_frac)))
    val_cut = min(val_cut, n_hours - 1)

    train_hours = set(unique_hours[:train_cut])
    val_hours = set(unique_hours[train_cut:val_cut])
    test_hours = set(unique_hours[val_cut:])

    train = (
        work[work["hour"].isin(train_hours)]
        .sort_values(["hour", "station_id"])
        .reset_index(drop=True)
    )
    val = (
        work[work["hour"].isin(val_hours)]
        .sort_values(["hour", "station_id"])
        .reset_index(drop=True)
    )
    test = (
        work[work["hour"].isin(test_hours)]
        .sort_values(["hour", "station_id"])
        .reset_index(drop=True)
    )
    return train, val, test"""Leakage-free calendar, lag, rolling features and chronological splits."""
