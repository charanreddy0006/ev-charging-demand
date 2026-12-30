"""Quantile forecasting (p10, p50, p90) and peak-hour error audit utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
DEFAULT_PEAK_HOURS: tuple[int, ...] = (17, 18, 19, 20, 21)


def quantile_label(q: float) -> str:
    """Return a canonical column label such as ``p10``, ``p50``, or ``p90``."""
    if not 0.0 < q < 1.0:
        raise ValueError(f"Quantile must be strictly between 0 and 1, got {q}.")
    pct = round(q * 100)
    if not np.isclose(q * 100, pct):
        return f"p{q * 100:g}"
    return f"p{int(pct)}"


def pinball_loss(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    quantile: float,
) -> float:
    """Compute mean pinball (quantile) loss for a given quantile ``q in (0, 1)``."""
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"Quantile must be strictly between 0 and 1, got {quantile}.")
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} != y_pred {yp.shape}.")
    if yt.size == 0:
        raise ValueError("Cannot compute pinball loss on empty arrays.")
    diff = yt - yp
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def interval_coverage(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    lower: Sequence[float] | np.ndarray | pd.Series,
    upper: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """Return the fraction of actuals falling inside ``[lower, upper]`` inclusive."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if not (yt.shape == lo.shape == hi.shape):
        raise ValueError("y_true, lower, and upper must have the same shape.")
    if yt.size == 0:
        raise ValueError("Cannot compute coverage on empty arrays.")
    return float(np.mean((yt >= lo) & (yt <= hi)))


def enforce_monotonic_quantiles(
    preds: pd.DataFrame,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Sort predicted quantile values row-wise to eliminate quantile crossing."""
    ordered = sorted(quantiles)
    cols = [quantile_label(q) for q in ordered]
    missing = [c for c in cols if c not in preds.columns]
    if missing:
        raise ValueError(f"Missing quantile columns: {missing}.")
    result = preds.copy()
    arr = np.sort(result[cols].to_numpy(dtype=float), axis=1)
    result[cols] = arr
    return result


def train_quantile_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    params: dict[str, Any] | None = None,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    early_stopping_rounds: int | None = 25,
) -> dict[float, Any]:
    """Train one LightGBM quantile regressor per requested quantile."""
    import lightgbm as lgb

    base_params: dict[str, Any] = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
    }
    if params:
        base_params.update(params)

    models: dict[float, Any] = {}
    for q in sorted(quantiles):
        if not 0.0 < q < 1.0:
            raise ValueError(f"Quantile must be strictly between 0 and 1, got {q}.")
        q_params = {**base_params, "objective": "quantile", "alpha": float(q)}
        model = lgb.LGBMRegressor(**q_params)
        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            if early_stopping_rounds:
                fit_kwargs["callbacks"] = [
                    lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)
                ]
        model.fit(X_train, y_train, **fit_kwargs)
        models[float(q)] = model
    return models


def predict_quantiles(
    models: dict[float, Any],
    X: pd.DataFrame,
    clip_non_negative: bool = True,
    enforce_monotonic: bool = True,
) -> pd.DataFrame:
    """Generate a DataFrame of quantile predictions keyed by ``p10``, ``p50``, ``p90``."""
    ordered = sorted(models.keys())
    data: dict[str, np.ndarray] = {}
    for q in ordered:
        preds = np.asarray(models[q].predict(X), dtype=float)
        if clip_non_negative:
            preds = np.clip(preds, 0.0, None)
        data[quantile_label(q)] = preds
    df = pd.DataFrame(data, index=X.index)
    if enforce_monotonic and len(ordered) > 1:
        df = enforce_monotonic_quantiles(df, ordered)
    return df


def audit_peak_hour_errors(
    y_true: pd.Series | np.ndarray,
    preds: pd.DataFrame,
    hours: pd.Series | Sequence[int] | np.ndarray,
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS,
    lower_col: str = "p10",
    median_col: str = "p50",
    upper_col: str = "p90",
) -> pd.DataFrame:
    """Compare MAE, RMSE, mean bias, and interval coverage on peak vs. off-peak hours."""
    yt = np.asarray(y_true, dtype=float)
    hrs = np.asarray(hours, dtype=int)
    if len(yt) != len(preds) or len(yt) != len(hrs):
        raise ValueError("y_true, preds, and hours must have the same length.")
    if yt.size == 0:
        raise ValueError("Cannot audit errors on empty inputs.")
    required = {lower_col, median_col, upper_col}
    missing = sorted(required - set(preds.columns))
    if missing:
        raise ValueError(f"Missing prediction columns: {missing}.")

    peak_set = set(int(h) for h in peak_hours)
    is_peak = np.isin(hrs, list(peak_set))
    p_lo = preds[lower_col].to_numpy(dtype=float)
    p_med = preds[median_col].to_numpy(dtype=float)
    p_hi = preds[upper_col].to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    for segment, mask in (
        ("overall", np.ones(len(yt), dtype=bool)),
        ("peak", is_peak),
        ("off_peak", ~is_peak),
    ):
        n = int(mask.sum())
        if n == 0:
            continue
        err = p_med[mask] - yt[mask]
        rows.append(
            {
                "segment": segment,
                "n_samples": n,
                "mae": float(np.mean(np.abs(err))),
                "rmse": float(np.sqrt(np.mean(err**2))),
                "bias": float(np.mean(err)),
                "coverage_p10_p90": interval_coverage(yt[mask], p_lo[mask], p_hi[mask]),
                "mean_interval_width": float(np.mean(p_hi[mask] - p_lo[mask])),
                "pinball_p50": pinball_loss(yt[mask], p_med[mask], 0.5),
            }
        )
    return pd.DataFrame(rows)
