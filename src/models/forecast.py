"""Demand forecasting on daily order count.

Pipeline:
    daily_orders DataFrame  →  feature engineering  →  LightGBM regressor
                            \\_  baselines (seasonal-naive, lag-1)

Outputs are designed so the runner script can pickle the trained model,
save predictions to parquet, and render plots without touching BQ.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

CALENDAR_FEATURES = [
    "dow", "month", "dom", "doy", "woy", "quarter",
    "is_weekend", "is_monday", "is_friday",
    "days_since_start",
]
LAG_FEATURES = ["lag_1", "lag_2", "lag_7", "lag_14", "lag_28"]
ROLLING_FEATURES = [
    "rolling_7d_mean", "rolling_7d_std",
    "rolling_14d_mean",
    "rolling_28d_mean", "rolling_28d_std",
]
HOLIDAY_FEATURES = ["is_holiday", "is_holiday_prev", "is_holiday_next"]
ALL_FEATURES = CALENDAR_FEATURES + LAG_FEATURES + ROLLING_FEATURES + HOLIDAY_FEATURES


def _build_kz_holidays(years: list[int]) -> set[pd.Timestamp]:
    kz = holidays.country_holidays("KZ", years=years)
    return {pd.Timestamp(d) for d in kz.keys()}


def make_features(
    df: pd.DataFrame,
    target_col: str = "n_orders",
    day_col: str = "day",
) -> pd.DataFrame:
    """Add calendar, lag, rolling and holiday features.

    `df` must be sorted ascending by `day_col` and have no gaps in the
    calendar (use ``etl.build_daily_orders`` to enforce this).
    """
    out = df.copy()
    out[day_col] = pd.to_datetime(out[day_col])
    out = out.sort_values(day_col).reset_index(drop=True)

    # Calendar
    d = out[day_col].dt
    out["dow"] = d.dayofweek
    out["month"] = d.month
    out["dom"] = d.day
    out["doy"] = d.dayofyear
    out["woy"] = d.isocalendar().week.astype("int32")
    out["quarter"] = d.quarter
    out["is_weekend"] = (out["dow"] >= 5).astype("int8")
    out["is_monday"] = (out["dow"] == 0).astype("int8")
    out["is_friday"] = (out["dow"] == 4).astype("int8")
    out["days_since_start"] = (out[day_col] - out[day_col].min()).dt.days

    # Lags — strictly use historical values (shift(k))
    for lag in (1, 2, 7, 14, 28):
        out[f"lag_{lag}"] = out[target_col].shift(lag)

    # Rolling — shift(1) so today is excluded from its own statistics
    base = out[target_col].shift(1)
    for window in (7, 14, 28):
        out[f"rolling_{window}d_mean"] = base.rolling(window).mean()
    out["rolling_7d_std"] = base.rolling(7).std()
    out["rolling_28d_std"] = base.rolling(28).std()

    # Holidays (Kazakhstan)
    years = sorted(set(d.year.unique().tolist()))
    kz = _build_kz_holidays(years)
    norm = out[day_col].dt.normalize()
    is_h = norm.isin(kz).astype("int8")
    out["is_holiday"] = is_h
    out["is_holiday_prev"] = is_h.shift(1, fill_value=0).astype("int8")
    out["is_holiday_next"] = is_h.shift(-1, fill_value=0).astype("int8")

    return out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def seasonal_naive_forecast(
    history: pd.Series, horizon: int, season: int = 7
) -> np.ndarray:
    """y_hat_{t+h} = y_{t+h-season}. Repeats the last `season` observations."""
    last_season = history.tail(season).to_numpy(dtype=float)
    reps = int(np.ceil(horizon / season))
    return np.tile(last_season, reps)[:horizon]


def lag1_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """y_hat = last observed value, repeated. The simplest baseline."""
    return np.full(horizon, float(history.iloc[-1]))


@dataclass
class ForecastResult:
    model: lgb.LGBMRegressor
    feature_cols: list[str]
    train: pd.DataFrame      # train rows with features + target
    test: pd.DataFrame       # test rows (held-out tail) with features + target + predictions
    metrics: dict[str, dict[str, float]]  # {model_name: {MAE, RMSE, MAPE, SMAPE}}


def train_lightgbm(
    df_features: pd.DataFrame,
    target_col: str = "n_orders",
    test_horizon: int = 30,
    skip_warmup_days: int = 60,
    feature_cols: list[str] | None = None,
    lgb_params: dict | None = None,
) -> ForecastResult:
    """Train LightGBM on history minus the last `test_horizon` days; evaluate.

    skip_warmup_days drops the first N days where the business was
    ramping up — those are noise for the model.
    """
    feature_cols = feature_cols or ALL_FEATURES
    lgb_params = lgb_params or dict(
        n_estimators=600, learning_rate=0.04, num_leaves=31,
        min_child_samples=15, feature_fraction=0.85,
        bagging_fraction=0.85, bagging_freq=5,
        objective="regression_l1", verbose=-1,
    )

    # Drop NaN rows from lag/rolling warm-up.
    work = df_features.dropna(subset=feature_cols).reset_index(drop=True)

    # Drop the first `skip_warmup_days` (business ramp-up).
    if skip_warmup_days > 0:
        work = work.iloc[skip_warmup_days:].reset_index(drop=True)

    train = work.iloc[:-test_horizon].copy()
    test = work.iloc[-test_horizon:].copy()
    log.info("Training on %d rows, testing on %d rows", len(train), len(test))

    model = lgb.LGBMRegressor(**lgb_params)
    model.fit(train[feature_cols], train[target_col])

    test["pred_lgbm"] = model.predict(test[feature_cols])
    test["pred_seasonal_naive"] = seasonal_naive_forecast(train[target_col], len(test))
    test["pred_lag1"] = lag1_forecast(train[target_col], len(test))

    metrics = {
        "lightgbm":        evaluate(test[target_col], test["pred_lgbm"]),
        "seasonal_naive":  evaluate(test[target_col], test["pred_seasonal_naive"]),
        "lag1":            evaluate(test[target_col], test["pred_lag1"]),
    }
    for name, m in metrics.items():
        log.info("[%s] MAE=%.2f  RMSE=%.2f  MAPE=%.2f%%", name, m["MAE"], m["RMSE"], m["MAPE"])

    return ForecastResult(model, feature_cols, train, test, metrics)


# ---------------------------------------------------------------------------
# Recursive multi-step prediction (for the post-history forecast)
# ---------------------------------------------------------------------------

def recursive_forecast(
    fitted: ForecastResult,
    history_full: pd.DataFrame,
    horizon_days: int,
    target_col: str = "n_orders",
    day_col: str = "day",
) -> pd.DataFrame:
    """Roll the fitted model forward `horizon_days` past the last observed day.

    Uses each new prediction as an input for the next step's lag/rolling
    features. Returns a DataFrame with [day, prediction] for the future.
    """
    cur = history_full.copy()
    cur[day_col] = pd.to_datetime(cur[day_col])
    last_day = cur[day_col].max()

    out_days: list[pd.Timestamp] = []
    out_preds: list[float] = []

    for step in range(1, horizon_days + 1):
        next_day = last_day + pd.Timedelta(days=step)
        # Append a stub row for `next_day` so feature engineering can compute lags.
        stub = pd.DataFrame({day_col: [next_day], target_col: [np.nan]})
        ext = pd.concat([cur, stub], ignore_index=True)
        feat = make_features(ext, target_col=target_col, day_col=day_col)
        last_row = feat.iloc[-1:][fitted.feature_cols]
        # Some lags/rolling at the very tail may still be NaN if cur was tiny —
        # not our case (we always have full 28-day history).
        if last_row.isna().any().any():
            last_row = last_row.fillna(method="ffill", axis=0).fillna(0)
        pred = float(fitted.model.predict(last_row)[0])
        pred = max(pred, 0.0)
        out_days.append(next_day)
        out_preds.append(pred)
        # Append the prediction back into history for the next iteration.
        cur = pd.concat(
            [cur, pd.DataFrame({day_col: [next_day], target_col: [pred]})],
            ignore_index=True,
        )

    return pd.DataFrame({day_col: out_days, "prediction": out_preds})


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def evaluate(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.maximum(np.abs(y_true), 1.0)
    mape = float(np.mean(np.abs(y_true - y_pred) / denom) * 100)
    smape = float(np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-6)) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "SMAPE": smape}
