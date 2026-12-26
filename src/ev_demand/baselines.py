"""Naive, seasonal-naive, and Ridge regression baselines for EV demand."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def evaluate_predictions(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Compute MAE and RMSE regression metrics."""
    true_arr = np.asarray(y_true, dtype=float)
    pred_arr = np.asarray(y_pred, dtype=float)
    if true_arr.shape != pred_arr.shape:
        msg = f"Shape mismatch: y_true={true_arr.shape}, y_pred={pred_arr.shape}"
        raise ValueError(msg)
    if len(true_arr) == 0:
        msg = "Cannot evaluate empty prediction arrays."
        raise ValueError(msg)

    mae = float(mean_absolute_error(true_arr, pred_arr))
    rmse = float(root_mean_squared_error(true_arr, pred_arr))
    return {"mae": mae, "rmse": rmse}


def naive_forecast(df: pd.DataFrame, *, lag_col: str = "lag_1h") -> np.ndarray:
    """Predict current demand as the previous hour's demand (persistence)."""
    if lag_col not in df.columns:
        msg = f"Missing required lag column: {lag_col}"
        raise ValueError(msg)
    return df[lag_col].to_numpy(dtype=float)


def seasonal_naive_forecast(df: pd.DataFrame, *, lag_col: str = "lag_24h") -> np.ndarray:
    """Predict current demand as the same hour on the previous day."""
    if lag_col not in df.columns:
        msg = f"Missing required seasonal lag column: {lag_col}"
        raise ValueError(msg)
    return df[lag_col].to_numpy(dtype=float)


def fit_predict_ridge(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    target_col: str = "energy_kwh",
    alpha: float = 1.0,
) -> tuple[Pipeline, np.ndarray]:
    """Fit a standardized Ridge regression model and return clipped non-negative predictions."""
    cols = list(feature_cols)
    if not cols:
        msg = "feature_cols must not be empty."
        raise ValueError(msg)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )
    pipeline.fit(train_df[cols], train_df[target_col].to_numpy(dtype=float))
    preds = np.clip(pipeline.predict(eval_df[cols]), a_min=0.0, a_max=None)
    return pipeline, preds


def run_baseline_benchmarks(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    target_col: str = "energy_kwh",
    naive_col: str = "lag_1h",
    seasonal_col: str = "lag_24h",
    alpha: float = 1.0,
) -> pd.DataFrame:
    """Evaluate naive, seasonal-naive, and Ridge baselines on a common evaluation split."""
    y_true = eval_df[target_col].to_numpy(dtype=float)
    rows: list[dict[str, float | str]] = []

    naive_metrics = evaluate_predictions(y_true, naive_forecast(eval_df, lag_col=naive_col))
    rows.append({"model": "naive", **naive_metrics})

    seasonal_metrics = evaluate_predictions(
        y_true, seasonal_naive_forecast(eval_df, lag_col=seasonal_col)
    )
    rows.append({"model": "seasonal_naive", **seasonal_metrics})

    _, ridge_preds = fit_predict_ridge(
        train_df,
        eval_df,
        feature_cols,
        target_col=target_col,
        alpha=alpha,
    )
    ridge_metrics = evaluate_predictions(y_true, ridge_preds)
    rows.append({"model": "ridge", **ridge_metrics})

    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
