"""Exploratory analysis helpers and demand visualizations for EV charging load."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize_hourly_profile(hourly: pd.DataFrame) -> pd.DataFrame:
    """Compute mean/peak energy load and occupancy by UTC hour of day."""
    if hourly.empty:
        return pd.DataFrame(
            columns=[
                "hour_of_day",
                "mean_energy_kwh",
                "peak_energy_kwh",
                "mean_occupancy_minutes",
                "mean_active_sessions",
            ]
        )

    work = hourly.copy()
    work["hour"] = pd.to_datetime(work["hour"], utc=True)
    work["hour_of_day"] = work["hour"].dt.hour

    profile = (
        work.groupby("hour_of_day", as_index=False)
        .agg(
            mean_energy_kwh=("energy_kwh", "mean"),
            peak_energy_kwh=("energy_kwh", "max"),
            mean_occupancy_minutes=("occupancy_minutes", "mean"),
            mean_active_sessions=("active_sessions", "mean"),
        )
        .sort_values("hour_of_day")
        .reset_index(drop=True)
    )
    return profile


def summarize_weekday_vs_weekend(hourly: pd.DataFrame) -> pd.DataFrame:
    """Compare average hourly energy demand on weekdays versus weekends."""
    if hourly.empty:
        return pd.DataFrame(columns=["hour_of_day", "day_type", "mean_energy_kwh"])

    work = hourly.copy()
    work["hour"] = pd.to_datetime(work["hour"], utc=True)
    work["hour_of_day"] = work["hour"].dt.hour
    work["day_type"] = np.where(work["hour"].dt.dayofweek >= 5, "weekend", "weekday")

    return (
        work.groupby(["hour_of_day", "day_type"], as_index=False)
        .agg(mean_energy_kwh=("energy_kwh", "mean"))
        .sort_values(["day_type", "hour_of_day"])
        .reset_index(drop=True)
    )


def plot_hourly_demand_profile(hourly: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a line chart of mean and peak hourly EV charging energy demand."""
    profile = summarize_hourly_profile(hourly)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    if not profile.empty:
        ax.plot(
            profile["hour_of_day"],
            profile["mean_energy_kwh"],
            marker="o",
            label="Mean load (kWh)",
        )
        ax.plot(
            profile["hour_of_day"],
            profile["peak_energy_kwh"],
            linestyle="--",
            label="Peak load (kWh)",
        )
    ax.set_title("Hourly EV Charging Demand Profile (UTC)")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Energy Load (kWh)")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_weekday_vs_weekend(hourly: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a comparison plot of weekday vs. weekend hourly energy demand."""
    summary = summarize_weekday_vs_weekend(hourly)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for day_type in ("weekday", "weekend"):
        subset = summary[summary["day_type"] == day_type]
        if not subset.empty:
            ax.plot(
                subset["hour_of_day"],
                subset["mean_energy_kwh"],
                marker="o",
                label=day_type.capitalize(),
            )
    ax.set_title("Weekday vs. Weekend Mean EV Charging Demand")
    ax.set_xlabel("Hour of Day (UTC)")
    ax.set_ylabel("Mean Energy Load (kWh)")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
