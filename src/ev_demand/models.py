"""LightGBM forecasting models with optional MLflow experiment tracking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ev_demand.baselines import evaluate_predictions

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbose": -1,
}


def train_lightgbm_model(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    target_col: str = "energy_kwh",
    val_df: pd.DataFrame | None = None,
    params: Mapping[str, Any] | None = None,
    early_stopping_rounds: int = 25,
) -> lgb.LGBMRegressor:
    """Train a LightGBM regressor on EV charging demand features."""
    cols = list(feature_cols)
    if not cols:
        msg = "feature_cols must not be empty."
        raise ValueError(msg)

    merged_params = {**DEFAULT_LGBM_PARAMS, **(dict(params) if params else {})}
    model = lgb.LGBMRegressor(**merged_params)

    X_train = train_df[cols]
    y_train = train_df[target_col].to_numpy(dtype=float)

    if val_df is not None and not val_df.empty:
        X_val = val_df[cols]
        y_val = val_df[target_col].to_numpy(dtype=float)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
        )
    else:
        model.fit(X_train, y_train)

    return model


def predict_demand(
    model: lgb.LGBMRegressor,
    df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> np.ndarray:
    """Generate non-negative EV charging demand predictions."""
    cols = list(feature_cols)
    raw = model.predict(df[cols])
    return np.clip(np.asarray(raw, dtype=float), a_min=0.0, a_max=None)


def train_and_evaluate_lightgbm(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    target_col: str = "energy_kwh",
    params: Mapping[str, Any] | None = None,
    log_to_mlflow: bool = False,
    experiment_name: str = "ev-charging-demand",
) -> tuple[lgb.LGBMRegressor, np.ndarray, dict[str, float]]:
    """Train LightGBM, evaluate MAE/RMSE on ``eval_df``, and optionally log to MLflow."""
    model = train_lightgbm_model(
        train_df,
        feature_cols,
        target_col=target_col,
        val_df=eval_df,
        params=params,
    )
    preds = predict_demand(model, eval_df, feature_cols)
    metrics = evaluate_predictions(eval_df[target_col].to_numpy(dtype=float), preds)

    if log_to_mlflow:
        try:
            import mlflow
        except ImportError as exc:
            msg = "MLflow is not installed. Install mlflow to enable experiment tracking."
            raise ImportError(msg) from exc

        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name="lightgbm"):
            mlflow.log_params({**DEFAULT_LGBM_PARAMS, **(dict(params) if params else {})})
            mlflow.log_metrics(metrics)

    return model, preds, metrics
