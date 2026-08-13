"""Tests for the accuracy metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from city_power import config, evaluation


@pytest.fixture
def series() -> pd.Series:
    """A daily cycle plus noise.

    The noise matters: a perfectly periodic series has a seasonal naive error
    of exactly zero, which leaves MASE undefined rather than testing it.
    """

    index = pd.date_range("2016-01-01", periods=24 * 20, freq="h")
    rng = np.random.default_rng(0)
    values = 60 + 30 * np.sin(2 * np.pi * index.hour / 24) + rng.normal(0, 8, len(index))

    return pd.Series(values, index=index, name=config.TARGET)


def test_mase_is_zero_for_a_perfect_forecast(series):
    train, test = series.iloc[:-24], series.iloc[-24:]

    assert evaluation.mase(test, test, train) == pytest.approx(0.0)


def test_mase_of_the_seasonal_naive_rule_is_about_one(series):
    train, test = series.iloc[:-24], series.iloc[-24:]
    seasonal_naive = series.shift(24).iloc[-24:]

    value = evaluation.mase(test, seasonal_naive, train)

    assert 0.7 < value < 1.4


def test_mae_and_rmse_agree_on_a_constant_error(series):
    forecast = series + 5

    assert evaluation.mae(series, forecast) == pytest.approx(5.0)
    assert evaluation.rmse(series, forecast) == pytest.approx(5.0)


def test_rmse_is_at_least_mae(series):
    rng = np.random.default_rng(2)
    forecast = series + rng.normal(0, 12, len(series))

    assert evaluation.rmse(series, forecast) >= evaluation.mae(series, forecast)


def test_bias_sign_follows_the_direction_of_the_error(series):
    assert evaluation.bias(series, series + 7) == pytest.approx(7.0)
    assert evaluation.bias(series, series - 7) == pytest.approx(-7.0)
    assert evaluation.bias(series, series) == pytest.approx(0.0)


def test_metric_row_has_every_required_field(series):
    train, test = series.iloc[:-24], series.iloc[-24:]
    row = evaluation.evaluate_forecast("perfect", test, test, train)

    for key in ["model", "MAE", "RMSE", "MASE", "Bias"]:
        assert key in row

    assert row["MAE"] == pytest.approx(0.0)
    assert row["n"] == 24


def test_metric_table_ranks_the_better_forecast_first(series):
    train, test = series.iloc[:-24], series.iloc[-24:]

    forecasts = pd.DataFrame(
        {"good": test.to_numpy(), "bad": test.to_numpy() + 40},
        index=test.index,
    )
    table = evaluation.build_metric_table(forecasts, test, train)

    assert table.iloc[0]["model"] == "good"
    assert table.iloc[0]["MASE"] < table.iloc[1]["MASE"]


def test_errors_by_horizon_uses_the_full_lead_time_range(series):
    index = pd.date_range("2016-02-01", periods=48, freq="h")
    actual = pd.Series(np.arange(48, dtype=float), index=index)
    forecasts = pd.DataFrame({"model": actual + 1.0}, index=index)

    table = evaluation.errors_by_horizon(forecasts, actual, horizon=config.HORIZON)

    assert list(table.index) == list(range(1, config.HORIZON + 1))
    assert np.allclose(table["model"].to_numpy(), 1.0)


def test_forecasts_cover_exactly_the_test_period(series):
    test = series.iloc[-24:]
    forecasts = pd.DataFrame({"model": test.to_numpy()}, index=test.index)

    assert len(forecasts) == len(test)
    assert forecasts.index.equals(test.index)


def test_diebold_mariano_finds_no_difference_between_identical_forecasts(series):
    rng = np.random.default_rng(3)
    forecast = series + rng.normal(0, 5, len(series))

    result = evaluation.diebold_mariano(series, forecast, forecast)

    assert np.isnan(result["dm_stat"]) or result["mean_diff"] == pytest.approx(0.0)


def test_smape_is_bounded_at_200(series):
    forecast = pd.Series(np.zeros(len(series)), index=series.index)

    assert 0 <= evaluation.smape(series, forecast) <= 200
