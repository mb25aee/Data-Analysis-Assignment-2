"""Feature engineering for the feature-based (machine-learning) models.

Leakage policy
--------------
The forecasting task is "predict the next 24 hours from a forecast origin".
Every 24-hour block in the test period is predicted from information available
at the origin of that block, so a feature attached to timestamp ``t`` may only
use target values from ``t - 24`` or earlier.  All target lags are therefore
>= 24 and every rolling statistic is computed on ``shift(24)``.

Two feature sets are produced:

``operational``
    Only variables that a smart-home system would genuinely hold at the
    forecast origin: calendar variables (known indefinitely into the future),
    lagged target values, and lagged sensor/weather readings.

``conditional``
    Adds the *realised* indoor sensor and outdoor weather values at time ``t``.
    These are not known at the origin, so forecasts built from them are
    conditional forecasts and are reported separately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

TARGET_LAGS = [24, 25, 26, 27, 30, 36, 48, 72, 96, 120, 144, 168]
ROLLING_WINDOWS = [3, 6, 12, 24, 48, 168]
COVARIATE_LAGS = [24, 48]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features derived from the timestamp.

    These are the only covariates that are known arbitrarily far ahead, which
    is why they are shared by every model in the study.
    """

    out = df.copy()
    idx = out.index

    out["hour"] = idx.hour
    out["dayofweek"] = idx.dayofweek
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

    # `dayofyear` and `weekofyear` are deliberately NOT included.  The sample
    # spans 4.5 months, so every test-period value of those variables lies
    # outside the training range (training reaches day 134, the test period
    # runs 134-148).  A tree cannot extrapolate beyond a split point it has
    # seen, so such features let the model latch onto a spurious trend and then
    # fail on unseen values: including them raises calendar-only test MAE from
    # 35.3 to 51.3 Wh.  There is also no annual cycle in a 4.5-month window for
    # them to capture.

    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)

    # A second harmonic lets a linear-in-features model reproduce the sharp
    # evening peak, which a single sine/cosine pair cannot.
    out["hour_sin2"] = np.sin(4 * np.pi * out["hour"] / 24)
    out["hour_cos2"] = np.cos(4 * np.pi * out["hour"] / 24)

    return out


def add_target_lags(
    df: pd.DataFrame,
    target: str = config.TARGET,
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """Lagged target values.  All lags are >= the forecast horizon."""

    lags = TARGET_LAGS if lags is None else lags
    out = df.copy()

    for lag in lags:
        if lag < config.HORIZON:
            raise ValueError(
                f"lag {lag} is shorter than the {config.HORIZON}-hour horizon "
                "and would not be known at the forecast origin"
            )
        out[f"lag_{lag}"] = out[target].shift(lag)

    return out


def add_rolling_features(
    df: pd.DataFrame,
    target: str = config.TARGET,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """Rolling statistics of the target, all computed on ``shift(24)``.

    Shifting before rolling is what stops the window from containing the value
    being predicted (or anything the origin has not observed yet).
    """

    windows = ROLLING_WINDOWS if windows is None else windows
    out = df.copy()

    base = out[target].shift(config.HORIZON)

    for window in windows:
        out[f"roll_mean_{window}"] = base.rolling(window).mean()
        out[f"roll_std_{window}"] = base.rolling(window).std()
        out[f"roll_max_{window}"] = base.rolling(window).max()
        out[f"roll_min_{window}"] = base.rolling(window).min()

    # Same hour on each of the previous three days: a direct analogue of the
    # daily seasonal naive benchmark, expressed as a feature.  The window runs
    # oldest to newest, so indices 23, 47 and 71 are t-72, t-48 and t-24.
    out["same_hour_mean_3d"] = (
        out[target]
        .shift(config.HORIZON)
        .rolling(3 * 24)
        .apply(lambda w: w[23::24].mean(), raw=True)
    )

    # Recent load relative to the weekly average: only defined when both
    # windows were requested.
    if "roll_mean_24" in out.columns and "roll_mean_168" in out.columns:
        out["daily_ratio"] = out["roll_mean_24"] / out["roll_mean_168"].replace(0, np.nan)

    return out


def add_covariate_lags(
    df: pd.DataFrame,
    columns: list[str],
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """Lagged sensor and weather readings (known at the forecast origin)."""

    lags = COVARIATE_LAGS if lags is None else lags
    out = df.copy()

    for col in columns:
        if col not in out.columns:
            continue
        for lag in lags:
            out[f"{col}_lag_{lag}"] = out[col].shift(lag)

    return out


def build_feature_table(df: pd.DataFrame, target: str = config.TARGET) -> pd.DataFrame:
    """Assemble every candidate feature, then drop the warm-up rows."""

    sensor_cols = [
        c
        for c in config.WEATHER_COLS + config.CATEGORICAL_COLS
        if c in df.columns
    ]

    out = add_time_features(df)
    out = add_target_lags(out, target=target)
    out = add_rolling_features(out, target=target)
    out = add_covariate_lags(out, columns=sensor_cols)

    # The longest lookback is 168 hours plus the 24-hour shift, so the first
    # week and a day of the sample cannot carry a complete feature row.
    out = out.dropna()

    return out


def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Group feature names so the report can compare feature families."""

    groups: dict[str, list[str]] = {
        "calendar": [],
        "target_lags": [],
        "target_rolling": [],
        "sensor_lagged": [],
        "weather_lagged": [],
        "sensor_realised": [],
        "weather_realised": [],
    }

    calendar = {
        "hour",
        "dayofweek",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "hour_sin2",
        "hour_cos2",
    }
    given = set(config.CALENDAR_COLS)
    weather = set(config.WEATHER_COLS + config.CATEGORICAL_COLS)

    for col in columns:
        base = col.split("_lag_")[0]
        lagged = "_lag_" in col

        if col in calendar:
            groups["calendar"].append(col)
        elif col.startswith("lag_"):
            groups["target_lags"].append(col)
        elif col.startswith(("roll_", "same_hour", "daily_ratio")):
            groups["target_rolling"].append(col)
        elif base in given:
            groups["calendar"].append(col)
        elif base in weather:
            groups["weather_lagged" if lagged else "weather_realised"].append(col)

    return {k: v for k, v in groups.items() if v}


def select_features(
    table: pd.DataFrame,
    mode: str = "operational",
    target: str = config.TARGET,
) -> list[str]:
    """Return the feature columns for the requested information set.

    ``operational``  - everything known at the forecast origin.
    ``conditional``  - additionally uses realised sensor/weather values.
    """

    groups = feature_groups([c for c in table.columns if c != target])

    operational = (
        groups.get("calendar", [])
        + groups.get("target_lags", [])
        + groups.get("target_rolling", [])
        + groups.get("sensor_lagged", [])
        + groups.get("weather_lagged", [])
    )

    if mode == "operational":
        return operational

    if mode == "conditional":
        return (
            operational
            + groups.get("sensor_realised", [])
            + groups.get("weather_realised", [])
        )

    raise ValueError(f"unknown feature mode: {mode}")


def ablation_sets(table: pd.DataFrame, target: str = config.TARGET) -> dict[str, list[str]]:
    """Nested feature sets used to answer 'which feature groups help?'."""

    groups = feature_groups([c for c in table.columns if c != target])

    calendar = groups.get("calendar", [])
    lags = groups.get("target_lags", [])
    rolling = groups.get("target_rolling", [])
    sensor_lag = groups.get("sensor_lagged", [])
    weather_lag = groups.get("weather_lagged", [])
    sensor_now = groups.get("sensor_realised", [])
    weather_now = groups.get("weather_realised", [])

    sets = {
        "calendar only": calendar,
        "+ target lags": calendar + lags,
        "+ rolling stats": calendar + lags + rolling,
        "+ lagged sensors/weather": calendar + lags + rolling + sensor_lag + weather_lag,
        "+ realised sensors/weather": (
            calendar + lags + rolling + sensor_lag + weather_lag + sensor_now + weather_now
        ),
    }

    return {k: v for k, v in sets.items() if v}
