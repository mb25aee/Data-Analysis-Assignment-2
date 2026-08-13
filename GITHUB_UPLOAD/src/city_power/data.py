"""Data acquisition and preparation for the Tetouan City power dataset.

A full year of ten minute readings from the distribution network of Tetouan in
northern Morocco, split across three supply zones and paired with local
weather.  This study forecasts Zone 1, the largest of the three.  Unlike a
single building, a distribution zone aggregates tens of thousands of customers,
so the series is smooth and strongly weather driven rather than spiky.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from . import config


def download_raw(force: bool = False):
    """Fetch the UCI archive and extract the CSV into ``data/raw``."""

    config.ensure_dirs()

    if config.RAW_FILE.exists() and not force:
        print(f"Raw data already present: {config.RAW_FILE}")
        return config.RAW_FILE

    print(f"Downloading {config.DATA_URL}")
    request = urllib.request.Request(
        config.DATA_URL, headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = response.read()

    archive = zipfile.ZipFile(io.BytesIO(payload))
    member = archive.namelist()[0]
    config.RAW_FILE.write_bytes(archive.read(member))
    print(f"Saved {member} to {config.RAW_FILE}")

    return config.RAW_FILE


def load_raw() -> pd.DataFrame:
    """Load the ten minute file and index it by timestamp.

    The three zone columns are kept: Zone 1 is the forecasting target, while
    Zones 2 and 3 are retained as covariates because they are measured at the
    same instant and are therefore unknown at the forecast origin, which makes
    them a useful test of the conditional against operational distinction.
    """

    download_raw()

    df = pd.read_csv(config.RAW_FILE)

    df[config.DATE_COL] = pd.to_datetime(df["DateTime"], format="%m/%d/%Y %H:%M")
    df = df.set_index(config.DATE_COL).sort_index()
    df = df.drop(columns=["DateTime"])

    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=config.RENAME)

    return df


def describe_raw(df: pd.DataFrame) -> dict:
    """Summary facts about the ten minute source, used in the report."""

    expected = pd.date_range(df.index.min(), df.index.max(), freq=config.RAW_FREQ)
    target = df[config.TARGET]

    return {
        "n_rows": len(df),
        "n_columns": df.shape[1],
        "start": df.index.min(),
        "end": df.index.max(),
        "duplicated_timestamps": int(df.index.duplicated().sum()),
        "expected_rows_on_regular_grid": len(expected),
        "missing_intervals": int(len(expected) - len(df)),
        "missing_cells": int(df.isna().sum().sum()),
        "target_min": float(target.min()),
        "target_max": float(target.max()),
        "target_mean": float(target.mean()),
        "target_median": float(target.median()),
        "zone1_share_of_city": float(
            target.sum() / df[["zone1", "zone2", "zone3"]].sum().sum()
        ),
    }


def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the ten minute readings to hourly means.

    Six readings per hour become one, which puts the daily seasonal period at
    24 rather than 144 and makes an exhaustive SARIMA order search affordable.
    """

    hourly = df.resample(config.FREQ).mean(numeric_only=True)

    n_missing = int(hourly[config.TARGET].isna().sum())
    if n_missing:
        print(f"Interpolating {n_missing} empty hourly slot(s)")

    hourly = hourly.interpolate(method="time", limit_direction="both")
    hourly = hourly.dropna(subset=[config.TARGET])
    hourly.index.name = config.DATE_COL

    return hourly.asfreq(config.FREQ)


def prepare_hourly(save: bool = True) -> pd.DataFrame:
    """Full path from the raw download to the modelling ready table."""

    raw = load_raw()
    hourly = to_hourly(raw)

    if save:
        config.ensure_dirs()
        hourly.to_csv(config.HOURLY_FILE)
        print(f"Hourly data saved to {config.HOURLY_FILE} {hourly.shape}")

    return hourly


def load_hourly() -> pd.DataFrame:
    """Load the cached hourly table, building it first if necessary."""

    if config.HOURLY_FILE.exists():
        df = pd.read_csv(config.HOURLY_FILE, index_col=0, parse_dates=True)
        return df.asfreq(config.FREQ)

    return prepare_hourly()


def train_test_split(
    df: pd.DataFrame, test_steps: int = config.TEST_STEPS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: everything except the final ``test_steps`` hours."""

    return df.iloc[:-test_steps], df.iloc[-test_steps:]


def sarima_window(train: pd.DataFrame, hours: int = config.SARIMA_TRAIN_HOURS) -> pd.DataFrame:
    """The recent slice of training data used to estimate the SARIMA models."""

    return train.iloc[-hours:] if len(train) > hours else train


def origin_schedule(
    test_index: pd.DatetimeIndex, horizon: int = config.HORIZON
) -> list[pd.DatetimeIndex]:
    """Split the test period into consecutive ``horizon`` step blocks."""

    n_blocks = len(test_index) // horizon

    return [test_index[i * horizon : (i + 1) * horizon] for i in range(n_blocks)]


def summarise_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics table for the report."""

    keep = [c for c in [config.TARGET] + config.WEATHER_COLS if c in df.columns]
    summary = df[keep].describe().T
    summary["missing"] = df[keep].isna().sum()

    return summary.round(2)


def seasonal_profiles(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Average demand by hour, weekday and month."""

    target = df[config.TARGET]

    weekday = target[target.index.dayofweek < 5]
    weekend = target[target.index.dayofweek >= 5]

    return {
        "hour": target.groupby(target.index.hour).mean(),
        "hour_std": target.groupby(target.index.hour).std(),
        "dayofweek": target.groupby(target.index.dayofweek).mean(),
        "month": target.groupby(target.index.month).mean(),
        "hour_weekday": weekday.groupby(weekday.index.hour).mean(),
        "hour_weekend": weekend.groupby(weekend.index.hour).mean(),
    }


def target_transform_diagnostics(df: pd.DataFrame) -> dict:
    """Shape of the target, and whether a log transform would help."""

    y = df[config.TARGET]
    log_y = np.log1p(y.clip(lower=0))

    return {
        "skew_raw": float(y.skew()),
        "skew_log": float(log_y.skew()),
        "kurtosis_raw": float(y.kurtosis()),
        "kurtosis_log": float(log_y.kurtosis()),
    }
