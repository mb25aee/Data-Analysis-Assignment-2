"""Tests for the feature engineering layer.

The most important property to protect is the leakage rule: a feature attached
to timestamp ``t`` must never contain information from after ``t - 24`` hours,
because the model has to produce forecasts up to 24 hours ahead of its origin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from city_power import config, features


def _covariate_names() -> list[str]:
    """Every measured covariate this project declares, in a stable order."""

    names: list[str] = []
    for group in (config.WEATHER_COLS, config.CATEGORICAL_COLS, config.CALENDAR_COLS):
        for name in group:
            if name not in names:
                names.append(name)

    return names


@pytest.fixture
def toy_frame() -> pd.DataFrame:
    """A synthetic frame carrying this project's own covariate columns.

    Building the fixture from the config rather than from hard coded names
    keeps the same test valid across the datasets in this family, which differ
    entirely in what they measure alongside the target.
    """

    index = pd.date_range("2016-01-01", periods=24 * 30, freq="h")
    rng = np.random.default_rng(0)

    daily = 50 + 40 * np.sin(2 * np.pi * index.hour / 24)
    frame = pd.DataFrame(
        {config.TARGET: daily + rng.normal(0, 5, len(index))},
        index=index,
    )

    for offset, name in enumerate(_covariate_names()):
        frame[name] = 10 + offset + rng.normal(0, 1, len(index))

    return frame


def test_time_features_match_the_index(toy_frame):
    out = features.add_time_features(toy_frame)

    assert (out["hour"] == out.index.hour).all()
    assert (out["dayofweek"] == out.index.dayofweek).all()
    assert (out["is_weekend"] == (out.index.dayofweek >= 5).astype(int)).all()

    # sin/cos encodings must lie on the unit circle
    radius = out["hour_sin"] ** 2 + out["hour_cos"] ** 2
    assert np.allclose(radius, 1.0)


def test_lag_features_do_not_use_future_target_values(toy_frame):
    out = features.add_target_lags(toy_frame)

    lag_24 = out["lag_24"].dropna()
    expected = toy_frame[config.TARGET].shift(24).dropna()

    assert np.allclose(lag_24.to_numpy(), expected.to_numpy())

    # The value at time t must equal the target 24 hours earlier, never later.
    t = out.index[100]
    assert out.loc[t, "lag_24"] == pytest.approx(toy_frame.loc[t - pd.Timedelta(hours=24), config.TARGET])


def test_lags_shorter_than_the_horizon_are_rejected(toy_frame):
    with pytest.raises(ValueError):
        features.add_target_lags(toy_frame, lags=[1])


def test_rolling_features_are_shifted_before_rolling(toy_frame):
    out = features.add_rolling_features(toy_frame, windows=[24, 168])

    t = out.index[200]
    window = toy_frame[config.TARGET].loc[
        t - pd.Timedelta(hours=24 + 23) : t - pd.Timedelta(hours=24)
    ]

    assert out.loc[t, "roll_mean_24"] == pytest.approx(window.mean())
    # The current value must not be inside the window.
    assert t not in window.index


def test_rolling_window_never_contains_the_forecast_target(toy_frame):
    """A blunt end-to-end leakage check.

    Corrupting every target value from a cut-off onwards must leave the feature
    rows up to 24 hours after that cut-off untouched.
    """

    table = features.build_feature_table(toy_frame)

    # Everything from `cut` onwards is unknown, so the last observed value -
    # the forecast origin - is one hour before it.  The next 24 hours are the
    # block this origin has to predict.
    cut = table.index[400]
    corrupted = toy_frame.copy()
    corrupted.loc[cut:, config.TARGET] = 1e6

    table_corrupted = features.build_feature_table(corrupted)

    feature_cols = features.select_features(table, mode="operational")
    block_end = cut + pd.Timedelta(hours=config.HORIZON - 1)
    unaffected = table.index[(table.index >= cut) & (table.index <= block_end)]

    pd.testing.assert_frame_equal(
        table.loc[unaffected, feature_cols],
        table_corrupted.loc[unaffected, feature_cols],
    )


def test_feature_table_has_no_missing_values(toy_frame):
    table = features.build_feature_table(toy_frame)

    assert not table.isna().any().any()
    assert len(table) > 0


def test_operational_features_exclude_realised_sensor_readings(toy_frame):
    table = features.build_feature_table(toy_frame)

    operational = features.select_features(table, mode="operational")
    conditional = features.select_features(table, mode="conditional")

    # The operational set must always be a subset of the conditional one.
    assert set(operational).issubset(set(conditional))

    measured = [c for c in config.WEATHER_COLS if c in table.columns]
    if not measured:
        pytest.skip("this dataset publishes no measured covariates")

    for name in measured:
        # A reading taken at the predicted timestamp is not known at the origin.
        assert name not in operational, f"{name} leaked into the operational set"
        assert name in conditional

        # Its lagged value is known, so the operational set may use it.
        lagged = f"{name}_lag_24"
        if lagged in table.columns:
            assert lagged in operational


def test_ablation_sets_are_nested(toy_frame):
    table = features.build_feature_table(toy_frame)
    sets = features.ablation_sets(table)

    sizes = [len(cols) for cols in sets.values()]
    assert sizes == sorted(sizes)

    stages = list(sets.values())
    for smaller, larger in zip(stages, stages[1:]):
        assert set(smaller).issubset(set(larger))
