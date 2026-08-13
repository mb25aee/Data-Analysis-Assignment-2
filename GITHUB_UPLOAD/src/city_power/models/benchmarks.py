"""Simple benchmark forecasts (Part 3 of the assignment).

Every function has the same signature: it receives the history available at the
forecast origin and the index of the block to be predicted.  This keeps the
benchmarks honest under the rolling-origin evaluation - they can never see a
value that lies at or beyond the origin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def mean_forecast(history: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Every future value equals the mean of the observed history."""

    return pd.Series(float(history.mean()), index=index, name="mean")


def naive_forecast(history: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Every future value equals the last observation (a random walk)."""

    return pd.Series(float(history.iloc[-1]), index=index, name="naive")


def seasonal_naive_forecast(
    history: pd.Series,
    index: pd.DatetimeIndex,
    seasonality: int,
) -> pd.Series:
    """Repeat the observation one full season earlier.

    With hourly data, ``seasonality=24`` gives "the same hour yesterday" and
    ``seasonality=168`` gives "the same hour last week".  If the horizon is
    longer than one season the rule is applied recursively to its own output.
    """

    values: list[float] = []
    buffer = list(history.to_numpy(dtype=float))

    for _ in range(len(index)):
        values.append(buffer[-seasonality])
        buffer.append(values[-1])

    name = "seasonal_naive_daily" if seasonality == config.DAILY_PERIOD else "seasonal_naive_weekly"

    return pd.Series(values, index=index, name=name)


def seasonal_naive_daily(history: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    return seasonal_naive_forecast(history, index, config.DAILY_PERIOD)


def seasonal_naive_weekly(history: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    return seasonal_naive_forecast(history, index, config.WEEKLY_PERIOD)


def drift_forecast(history: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Extrapolate the straight line joining the first and last observations."""

    n = len(history)
    slope = (float(history.iloc[-1]) - float(history.iloc[0])) / (n - 1)

    values = [float(history.iloc[-1]) + slope * step for step in range(1, len(index) + 1)]

    return pd.Series(values, index=index, name="drift")


def seasonal_mean_forecast(
    history: pd.Series,
    index: pd.DatetimeIndex,
    weeks: int = 4,
) -> pd.Series:
    """Average of the same hour-of-week over the previous ``weeks`` weeks.

    This is not required by the brief, but it is the natural "smoothed" version
    of the seasonal naive rule and shows how much of the benchmark error is
    noise rather than structure.
    """

    lookback = history.iloc[-weeks * config.WEEKLY_PERIOD :]
    profile = lookback.groupby(
        [lookback.index.dayofweek, lookback.index.hour]
    ).mean()

    values = [
        float(profile.get((ts.dayofweek, ts.hour), float(history.mean()))) for ts in index
    ]

    return pd.Series(values, index=index, name="seasonal_mean_hourofweek")


BENCHMARKS = {
    "mean": mean_forecast,
    "naive": naive_forecast,
    "seasonal_naive_daily": seasonal_naive_daily,
    "seasonal_naive_weekly": seasonal_naive_weekly,
    "drift": drift_forecast,
    "seasonal_mean_hourofweek": seasonal_mean_forecast,
}


def run_all_benchmarks(
    y: pd.Series,
    blocks: list[pd.DatetimeIndex],
    include_extra: bool = True,
) -> pd.DataFrame:
    """Run every benchmark over the rolling-origin schedule.

    For each 24-hour block the history is everything strictly before the block,
    so the returned frame contains only genuine out-of-sample forecasts.
    """

    names = list(BENCHMARKS)
    if not include_extra:
        names = [n for n in names if n != "seasonal_mean_hourofweek"]

    pieces = {name: [] for name in names}

    for block in blocks:
        history = y.loc[: block[0] - pd.Timedelta(hours=1)]

        for name in names:
            pieces[name].append(BENCHMARKS[name](history, block))

    return pd.DataFrame({name: pd.concat(parts) for name, parts in pieces.items()})


def naive_prediction_interval(
    history: pd.Series,
    index: pd.DatetimeIndex,
    seasonality: int = config.DAILY_PERIOD,
    level: float = 0.95,
) -> pd.DataFrame:
    """Analytic interval for the seasonal naive forecast.

    The h-step error variance of a seasonal random walk grows with the number
    of complete seasons in the horizon, which is why the band widens in steps.
    """

    from scipy import stats

    point = seasonal_naive_forecast(history, index, seasonality)

    diffs = history.diff(seasonality).dropna()
    sigma = float(diffs.std())

    z = float(stats.norm.ppf(0.5 + level / 2))
    steps = np.arange(1, len(index) + 1)
    k = np.floor((steps - 1) / seasonality) + 1
    width = z * sigma * np.sqrt(k)

    return pd.DataFrame(
        {"mean": point, "lower": point - width, "upper": point + width}, index=index
    )
