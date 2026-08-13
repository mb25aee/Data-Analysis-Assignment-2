"""Forecast accuracy metrics and error diagnostics.

All models are scored on exactly the same 336 hourly test points, and MASE is
scaled by the *training* in-sample seasonal naive error so the scale is a
property of the data rather than of any single model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

from . import config


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean forecast error; positive means the model over-forecasts."""
    return float(np.mean(np.asarray(y_pred) - np.asarray(y_true)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    nonzero = y_true != 0
    if not nonzero.any():
        return float("nan")
    return float(
        100 * np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]))
    )


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE: bounded, and safe for a series with near-zero values."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    valid = denom != 0
    if not valid.any():
        return float("nan")
    return float(100 * np.mean(np.abs(y_true[valid] - y_pred[valid]) / denom[valid]))


def seasonal_naive_scale(y_train, seasonality: int = config.DAILY_PERIOD) -> float:
    """In-sample MAE of the seasonal naive forecast on the training data."""

    y_train = np.asarray(pd.Series(y_train).astype(float))
    errors = np.abs(y_train[seasonality:] - y_train[:-seasonality])

    return float(errors.mean())


def mase(
    y_true,
    y_pred,
    y_train,
    seasonality: int = config.DAILY_PERIOD,
) -> float:
    """Mean absolute scaled error.

    MASE < 1 means the forecast beats an in-sample daily seasonal naive rule.
    """

    scale = seasonal_naive_scale(y_train, seasonality)
    if scale == 0:
        return float("nan")

    return mae(y_true, y_pred) / scale


def evaluate_forecast(name: str, y_true, y_pred, y_train) -> dict:
    """Metric row for a single model."""

    y_true = pd.Series(y_true).astype(float)
    y_pred = pd.Series(np.asarray(y_pred, dtype=float), index=y_true.index)

    valid = y_true.notna() & y_pred.notna()
    y_true, y_pred = y_true[valid], y_pred[valid]

    return {
        "model": name,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train),
        "Bias": bias(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "n": int(len(y_true)),
    }


def build_metric_table(
    forecasts: pd.DataFrame,
    actual: pd.Series,
    y_train,
    sort_by: str = "MASE",
) -> pd.DataFrame:
    """Score every forecast column against the actuals."""

    rows = [
        evaluate_forecast(col, actual, forecasts[col], y_train)
        for col in forecasts.columns
        if col != "actual"
    ]

    table = pd.DataFrame(rows).sort_values(sort_by).reset_index(drop=True)

    best_benchmark = benchmark_baseline(table)
    if best_benchmark is not None:
        table["skill_vs_best_benchmark_%"] = (
            100 * (best_benchmark - table["MAE"]) / best_benchmark
        )

    return table


BENCHMARK_NAMES = [
    "mean",
    "naive",
    "seasonal_naive_daily",
    "seasonal_naive_weekly",
    "drift",
]


def benchmark_baseline(table: pd.DataFrame) -> float | None:
    """MAE of the strongest benchmark, used as the reference for skill scores."""

    mask = table["model"].isin(BENCHMARK_NAMES)
    if not mask.any():
        return None

    return float(table.loc[mask, "MAE"].min())


def strongest_benchmark(table: pd.DataFrame) -> str | None:
    mask = table["model"].isin(BENCHMARK_NAMES)
    if not mask.any():
        return None

    return str(table.loc[mask].sort_values("MAE").iloc[0]["model"])


def errors_by_horizon(
    forecasts: pd.DataFrame,
    actual: pd.Series,
    horizon: int = config.HORIZON,
) -> pd.DataFrame:
    """Absolute error averaged over each lead time 1 ... 24 hours ahead."""

    steps = np.arange(len(actual)) % horizon + 1

    rows = {}
    for col in forecasts.columns:
        if col == "actual":
            continue
        abs_err = (forecasts[col] - actual).abs()
        rows[col] = abs_err.groupby(steps).mean()

    out = pd.DataFrame(rows)
    out.index.name = "lead_time_hours"

    return out


def errors_by_hour_of_day(forecasts: pd.DataFrame, actual: pd.Series) -> pd.DataFrame:
    """Absolute error averaged over the hour of day being predicted."""

    hours = actual.index.hour

    rows = {}
    for col in forecasts.columns:
        if col == "actual":
            continue
        abs_err = (forecasts[col] - actual).abs()
        rows[col] = abs_err.groupby(hours).mean()

    out = pd.DataFrame(rows)
    out.index.name = "hour_of_day"

    return out


def residual_diagnostics(residuals: pd.Series, nlags: int = 48) -> dict:
    """Ljung-Box test plus summary statistics of a residual series."""

    residuals = pd.Series(residuals).dropna()

    lb = acorr_ljungbox(residuals, lags=[24, 48], return_df=True)
    acf_values = acf(residuals, nlags=nlags, fft=True)

    return {
        "mean": float(residuals.mean()),
        "std": float(residuals.std()),
        "skew": float(residuals.skew()),
        "kurtosis": float(residuals.kurtosis()),
        "ljung_box_lag24_stat": float(lb.loc[24, "lb_stat"]),
        "ljung_box_lag24_pvalue": float(lb.loc[24, "lb_pvalue"]),
        "ljung_box_lag48_stat": float(lb.loc[48, "lb_stat"]),
        "ljung_box_lag48_pvalue": float(lb.loc[48, "lb_pvalue"]),
        "acf": acf_values,
    }


def diebold_mariano(
    actual: pd.Series,
    forecast_a: pd.Series,
    forecast_b: pd.Series,
    h: int = config.HORIZON,
) -> dict:
    """Diebold-Mariano test on absolute-error differentials.

    A small p-value means the two forecasts are not equally accurate.  The
    long-run variance uses a Newey-West correction with ``h - 1`` lags because
    multi-step forecast errors are autocorrelated by construction.
    """

    actual = pd.Series(actual).astype(float)
    a = pd.Series(forecast_a).astype(float).reindex(actual.index)
    b = pd.Series(forecast_b).astype(float).reindex(actual.index)

    valid = actual.notna() & a.notna() & b.notna()
    d = (actual[valid] - a[valid]).abs() - (actual[valid] - b[valid]).abs()

    n = len(d)
    d_bar = float(d.mean())
    d_centered = d - d_bar

    gamma0 = float((d_centered**2).mean())
    long_run = gamma0
    for lag in range(1, min(h, n - 1)):
        cov = float((d_centered.iloc[lag:] * d_centered.iloc[:-lag].to_numpy()).mean())
        long_run += 2 * (1 - lag / h) * cov

    if long_run <= 0 or n == 0:
        return {"dm_stat": float("nan"), "p_value": float("nan"), "mean_diff": d_bar}

    dm_stat = d_bar / np.sqrt(long_run / n)

    from scipy import stats

    p_value = float(2 * (1 - stats.norm.cdf(abs(dm_stat))))

    return {"dm_stat": float(dm_stat), "p_value": p_value, "mean_diff": d_bar}


def pairwise_dm_table(
    forecasts: pd.DataFrame, actual: pd.Series, reference: str
) -> pd.DataFrame:
    """Test every model against a reference model (normally the best benchmark)."""

    rows = []
    for col in forecasts.columns:
        if col in {"actual", reference}:
            continue
        result = diebold_mariano(actual, forecasts[col], forecasts[reference])
        rows.append(
            {
                "model": col,
                "reference": reference,
                "mean_MAE_difference": result["mean_diff"],
                "DM_statistic": result["dm_stat"],
                "p_value": result["p_value"],
            }
        )

    return pd.DataFrame(rows).sort_values("mean_MAE_difference").reset_index(drop=True)
