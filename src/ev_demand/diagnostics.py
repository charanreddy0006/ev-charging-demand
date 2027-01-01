"""Feature importance and residual error diagnostics by station and hour."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def extract_feature_importance(
    model: Any,
    feature_names: Sequence[str],
    top_n: int | None = None,
) -> pd.DataFrame:
    """Return a sorted table of feature importances and normalized shares."""
    names = list(feature_names)
    if not names:
        raise ValueError("feature_names cannot be empty.")

    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    elif hasattr(model, "booster_"):
        raw = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
    else:
        raise TypeError("Model must expose feature_importances_, coef_, or booster_.")

    if len(raw) != len(names):
        raise ValueError(f"Expected {len(names)} importances, got {len(raw)}.")

    total = float(np.sum(raw))
    share = raw / total if total > 0.0 else np.zeros_like(raw)

    df = (
        pd.DataFrame({"feature": names, "importance": raw, "share": share})
        .sort_values(by="importance", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    df["rank"] = np.arange(1, len(df) + 1)
    if top_n is not None:
        if top_n <= 0:
            raise ValueError("top_n must be positive.")
        df = df.head(top_n).reset_index(drop=True)
    return df


def compute_residuals(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    station_ids: Sequence[Any] | np.ndarray | pd.Series | None = None,
    hours: Sequence[int] | np.ndarray | pd.Series | None = None,
) -> pd.DataFrame:
    """Build a row-level residual diagnostics frame (``residual = predicted - actual``)."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError(f"Shape mismatch: y_true {actual.shape} != y_pred {predicted.shape}.")
    if actual.size == 0:
        raise ValueError("Cannot compute residuals on empty inputs.")

    residual = predicted - actual
    data: dict[str, Any] = {
        "actual": actual,
        "predicted": predicted,
        "residual": residual,
        "abs_error": np.abs(residual),
        "squared_error": residual**2,
    }
    if station_ids is not None:
        stations = np.asarray(station_ids)
        if len(stations) != len(actual):
            raise ValueError("station_ids must have the same length as y_true.")
        data["station_id"] = stations
    if hours is not None:
        hrs = np.asarray(hours, dtype=int)
        if len(hrs) != len(actual):
            raise ValueError("hours must have the same length as y_true.")
        data["hour"] = hrs
    return pd.DataFrame(data)


def summarize_residuals_by_station(
    residuals: pd.DataFrame,
    station_col: str = "station_id",
) -> pd.DataFrame:
    """Aggregate residual error metrics per station, sorted by worst MAE first."""
    required = {station_col, "residual", "abs_error", "squared_error"}
    missing = sorted(required - set(residuals.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}.")
    if residuals.empty:
        raise ValueError("Cannot summarize empty residuals DataFrame.")

    grouped = residuals.groupby(station_col, observed=True)
    summary = grouped.agg(
        n_samples=("residual", "size"),
        mae=("abs_error", "mean"),
        mse=("squared_error", "mean"),
        bias=("residual", "mean"),
        max_abs_error=("abs_error", "max"),
        p95_abs_error=("abs_error", lambda s: float(np.quantile(s, 0.95))),
    ).reset_index()
    summary["rmse"] = np.sqrt(summary.pop("mse"))
    cols = [station_col, "n_samples", "mae", "rmse", "bias", "max_abs_error", "p95_abs_error"]
    return (
        summary[cols]
        .sort_values(by=["mae", station_col], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )


def summarize_residuals_by_hour(
    residuals: pd.DataFrame,
    hour_col: str = "hour",
) -> pd.DataFrame:
    """Aggregate residual error metrics by hour of day (0-23)."""
    required = {hour_col, "residual", "abs_error", "squared_error"}
    missing = sorted(required - set(residuals.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}.")
    if residuals.empty:
        raise ValueError("Cannot summarize empty residuals DataFrame.")

    grouped = residuals.groupby(hour_col, observed=True)
    summary = grouped.agg(
        n_samples=("residual", "size"),
        mae=("abs_error", "mean"),
        mse=("squared_error", "mean"),
        bias=("residual", "mean"),
    ).reset_index()
    summary["rmse"] = np.sqrt(summary.pop("mse"))
    return summary[[hour_col, "n_samples", "mae", "rmse", "bias"]].sort_values(hour_col).reset_index(drop=True)


def find_worst_stations(
    station_summary: pd.DataFrame,
    n: int = 5,
    metric: str = "mae",
) -> pd.DataFrame:
    """Return the top ``n`` highest-error stations by ``metric``."""
    if n <= 0:
        raise ValueError("n must be positive.")
    if metric not in station_summary.columns:
        raise ValueError(f"Metric column '{metric}' not found.")
    return (
        station_summary.sort_values(by=metric, ascending=False, kind="mergesort")
        .head(n)
        .reset_index(drop=True)
    )


def plot_station_residuals(
    station_summary: pd.DataFrame,
    output_path: str | Path,
    station_col: str = "station_id",
    metric: str = "mae",
    top_n: int = 15,
) -> Path:
    """Save a horizontal bar chart of the highest-error stations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = find_worst_stations(station_summary, n=top_n, metric=metric).iloc[::-1]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.4 * len(top))))
    ax.barh(top[station_col].astype(str), top[metric], color="#2c6e91")
    ax.set_xlabel(metric.upper())
    ax.set_ylabel("Station")
    ax.set_title(f"Top {len(top)} Stations by {metric.upper()}")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
