"""Tests for data preparation and the train/test split."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.tseries.frequencies import to_offset

from city_power import config, data


RAW_FREQ = getattr(config, "RAW_FREQ", "h")
# to_offset copes with bare aliases such as "h" and "min", which Timedelta
# rejects without a leading number.
_STEP = pd.Timedelta(to_offset(RAW_FREQ))
PER_HOUR = max(1, int(pd.Timedelta("1h") / _STEP))


@pytest.fixture
def ten_minute_frame() -> pd.DataFrame:
    """A synthetic source frame at this project's own raw sampling frequency.

    The datasets in this family are published at ten minute, quarter hourly,
    minute and hourly resolution, so the fixture is built from the declared
    RAW_FREQ rather than assuming one of them.
    """

    index = pd.date_range("2016-01-01", periods=PER_HOUR * 24 * 30, freq=RAW_FREQ)
    rng = np.random.default_rng(0)

    frame = pd.DataFrame(
        {config.TARGET: 60 + rng.normal(0, 10, len(index))},
        index=index,
    )

    for name in list(config.WEATHER_COLS)[:1]:
        frame[name] = 5 + rng.normal(0, 2, len(index))

    return frame


def test_hourly_aggregation_produces_a_regular_grid(ten_minute_frame):
    hourly = data.to_hourly(ten_minute_frame)

    assert hourly.index.freqstr.lower() == "h"
    assert len(hourly) in (24 * 30, 24 * 30 - 1)
    assert hourly.index.to_series().diff().dropna().nunique() == 1


@pytest.mark.skipif(
    PER_HOUR == 1,
    reason="this source is published hourly, so no averaging takes place",
)
def test_hourly_values_are_the_mean_of_their_sub_hourly_readings(ten_minute_frame):
    hourly = data.to_hourly(ten_minute_frame)

    first_hour = ten_minute_frame.iloc[:PER_HOUR][config.TARGET].mean()
    assert hourly[config.TARGET].iloc[0] == pytest.approx(first_hour)


def test_gaps_are_filled_so_the_target_has_no_missing_values(ten_minute_frame):
    punctured = ten_minute_frame.drop(ten_minute_frame.index[100:130])

    hourly = data.to_hourly(punctured)

    assert not hourly[config.TARGET].isna().any()


def test_train_test_split_is_chronological_and_the_right_size(ten_minute_frame):
    hourly = data.to_hourly(ten_minute_frame)
    train, test = data.train_test_split(hourly, test_steps=config.TEST_STEPS)

    assert len(test) == config.TEST_STEPS
    assert len(train) + len(test) == len(hourly)
    assert train.index.max() < test.index.min()


def test_origin_schedule_splits_the_test_period_into_daily_blocks(ten_minute_frame):
    hourly = data.to_hourly(ten_minute_frame)
    _, test = data.train_test_split(hourly, test_steps=config.TEST_STEPS)

    blocks = data.origin_schedule(test.index, horizon=config.HORIZON)

    assert len(blocks) == config.TEST_DAYS
    assert blocks[0][0] == test.index[0]
    assert blocks[-1][-1] == test.index[-1]


@pytest.mark.skipif(
    not config.HOURLY_FILE.exists(),
    reason="processed data not built yet; run scripts/download_data.py",
)
def test_processed_dataset_has_no_missing_target_values():
    hourly = data.load_hourly()

    assert not hourly[config.TARGET].isna().any()
    assert (hourly[config.TARGET] >= 0).all()
    assert hourly.index.is_monotonic_increasing
    assert not hourly.index.duplicated().any()
