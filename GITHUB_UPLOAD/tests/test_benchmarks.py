"""Tests for the benchmark forecasts and the rolling-origin schedule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from city_power import config, data
from city_power.models import benchmarks


@pytest.fixture
def series() -> pd.Series:
    index = pd.date_range("2016-01-01", periods=24 * 40, freq="h")
    values = 60 + 30 * np.sin(2 * np.pi * index.hour / 24)

    return pd.Series(values, index=index, name=config.TARGET)


@pytest.fixture
def blocks(series) -> list[pd.DatetimeIndex]:
    test_index = series.index[-14 * 24 :]
    return data.origin_schedule(test_index, horizon=config.HORIZON)


def test_forecast_length_matches_the_requested_index(series):
    history = series.iloc[:-24]
    index = series.index[-24:]

    for name, function in benchmarks.BENCHMARKS.items():
        forecast = function(history, index)
        assert len(forecast) == len(index), name
        assert forecast.index.equals(index), name


def test_naive_forecast_repeats_the_last_observation(series):
    history = series.iloc[:-24]
    index = series.index[-24:]

    forecast = benchmarks.naive_forecast(history, index)

    assert (forecast == history.iloc[-1]).all()


def test_mean_forecast_is_the_history_mean(series):
    history = series.iloc[:-24]
    index = series.index[-24:]

    forecast = benchmarks.mean_forecast(history, index)

    assert forecast.iloc[0] == pytest.approx(history.mean())


def test_seasonal_naive_reproduces_a_perfectly_periodic_series(series):
    history = series.iloc[:-24]
    index = series.index[-24:]

    forecast = benchmarks.seasonal_naive_forecast(history, index, config.DAILY_PERIOD)

    assert np.allclose(forecast.to_numpy(), series.loc[index].to_numpy())


def test_seasonal_naive_daily_uses_the_same_hour_yesterday(series):
    history = series.iloc[:-24]
    index = series.index[-24:]

    forecast = benchmarks.seasonal_naive_daily(history, index)

    for timestamp in index:
        assert forecast.loc[timestamp] == pytest.approx(
            series.loc[timestamp - pd.Timedelta(hours=24)]
        )


def test_seasonal_naive_weekly_uses_the_same_hour_last_week(series):
    history = series.iloc[:-24]
    index = series.index[-24:]

    forecast = benchmarks.seasonal_naive_weekly(history, index)

    for timestamp in index:
        assert forecast.loc[timestamp] == pytest.approx(
            series.loc[timestamp - pd.Timedelta(hours=168)]
        )


def test_drift_extrapolates_a_straight_line():
    index = pd.date_range("2016-01-01", periods=100, freq="h")
    linear = pd.Series(np.arange(100, dtype=float), index=index)

    future = pd.date_range(index[-1] + pd.Timedelta(hours=1), periods=5, freq="h")
    forecast = benchmarks.drift_forecast(linear, future)

    # slope = (99 - 0) / 99 = 1, so the line continues 100, 101, ...
    assert np.allclose(forecast.to_numpy(), [100, 101, 102, 103, 104])


def test_rolling_origin_blocks_tile_the_test_period(series, blocks):
    assert len(blocks) == 14
    assert all(len(block) == config.HORIZON for block in blocks)

    joined = pd.DatetimeIndex(np.concatenate([b.to_numpy() for b in blocks]))
    assert joined.equals(series.index[-14 * 24 :])


def test_benchmarks_never_look_past_their_origin(series, blocks):
    """Corrupting the test period must not change forecasts made before it."""

    forecasts = benchmarks.run_all_benchmarks(series, blocks)

    corrupted = series.copy()
    corrupted.loc[blocks[0][0] :] = 1e6
    forecasts_corrupted = benchmarks.run_all_benchmarks(corrupted, blocks)

    first_block = blocks[0]
    pd.testing.assert_frame_equal(
        forecasts.loc[first_block], forecasts_corrupted.loc[first_block]
    )


def test_run_all_benchmarks_covers_the_whole_test_period(series, blocks):
    forecasts = benchmarks.run_all_benchmarks(series, blocks)

    assert len(forecasts) == 14 * config.HORIZON
    assert not forecasts.isna().any().any()
    assert "seasonal_naive_daily" in forecasts.columns
    assert "seasonal_naive_weekly" in forecasts.columns


def test_prediction_interval_contains_the_point_forecast(series, blocks):
    history = series.loc[: blocks[0][0] - pd.Timedelta(hours=1)]
    interval = benchmarks.naive_prediction_interval(history, blocks[0])

    assert (interval["lower"] <= interval["mean"]).all()
    assert (interval["mean"] <= interval["upper"]).all()
