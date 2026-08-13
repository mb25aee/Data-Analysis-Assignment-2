"""Time-series foundation model (Part 7 of the assignment).

The model used is **Chronos-Bolt** (Ansari et al., 2024), a T5-based encoder-
decoder that was pre-trained on a large corpus of real and synthetic time
series.  It is applied here **zero-shot**: no parameter of the network is
updated on the appliance data.  At each forecast origin the model receives the
most recent ``CHRONOS_CONTEXT`` hourly observations of the target and emits a
set of quantiles for the next 24 hours.

Covariates
----------
Chronos-Bolt is univariate - it cannot read the weather or calendar columns.  To answer "does the foundation model benefit from
covariates?" a second, covariate-informed variant is provided: the zero-shot
median is combined with calendar variables in a small ridge regression that is
itself estimated only on training-period origins.  This is a light-touch
adaptation layer rather than a fine-tune of the network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config

_PIPELINE = None


def load_pipeline(model_name: str = config.CHRONOS_MODEL, device: str = "cpu"):
    """Load (and memoise) the Chronos pipeline.

    The weights are downloaded from the Hugging Face hub the first time this
    runs and cached locally afterwards.
    """

    global _PIPELINE

    if _PIPELINE is not None:
        return _PIPELINE

    import torch
    from chronos import BaseChronosPipeline

    print(f"Loading foundation model {model_name} on {device} ...")

    _PIPELINE = BaseChronosPipeline.from_pretrained(
        model_name,
        device_map=device,
        torch_dtype=torch.float32,
    )

    return _PIPELINE


def is_available() -> bool:
    """True if torch and chronos can be imported."""

    try:
        import chronos  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False

    return True


def forecast_block(
    history: pd.Series,
    index: pd.DatetimeIndex,
    pipeline=None,
    context_length: int = config.CHRONOS_CONTEXT,
    quantiles: list[float] | None = None,
) -> pd.DataFrame:
    """Zero-shot forecast of one block from the history before it."""

    import torch

    pipeline = pipeline or load_pipeline()
    quantiles = quantiles or config.CHRONOS_QUANTILES

    context = torch.tensor(
        history.iloc[-context_length:].to_numpy(dtype="float32"), dtype=torch.float32
    ).unsqueeze(0)

    quantile_preds, mean_pred = pipeline.predict_quantiles(
        context,
        prediction_length=len(index),
        quantile_levels=quantiles,
    )

    q = quantile_preds[0].detach().numpy()  # (prediction_length, n_quantiles)
    mean = mean_pred[0].detach().numpy()

    median_idx = int(np.argmin(np.abs(np.asarray(quantiles) - 0.5)))

    return pd.DataFrame(
        {
            "mean": np.clip(mean, 0, None),
            "median": np.clip(q[:, median_idx], 0, None),
            "lower": np.clip(q[:, 0], 0, None),
            "upper": np.clip(q[:, -1], 0, None),
        },
        index=index,
    )


def rolling_origin_forecast(
    y: pd.Series,
    blocks: list[pd.DatetimeIndex],
    context_length: int = config.CHRONOS_CONTEXT,
    name: str = "foundation_model",
    verbose: bool = True,
) -> tuple[pd.Series, pd.DataFrame]:
    """Run the zero-shot model over every 24-hour block of the test period."""

    pipeline = load_pipeline()

    means, frames = [], []

    for i, block in enumerate(blocks, start=1):
        history = y.loc[: block[0] - pd.Timedelta(hours=1)]
        forecast = forecast_block(history, block, pipeline=pipeline, context_length=context_length)

        means.append(forecast["median"])
        frames.append(forecast)

        if verbose:
            print(f"  Chronos origin {i}/{len(blocks)} at {block[0]}")

    series = pd.concat(means)
    series.name = name

    return series, pd.concat(frames)


def _calendar_design(index: pd.DatetimeIndex, base: np.ndarray) -> pd.DataFrame:
    """Design matrix for the covariate-informed adaptation layer."""

    hour = index.hour
    dow = index.dayofweek

    return pd.DataFrame(
        {
            "chronos": base,
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "hour_sin2": np.sin(4 * np.pi * hour / 24),
            "hour_cos2": np.cos(4 * np.pi * hour / 24),
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "is_weekend": (dow >= 5).astype(float),
        },
        index=index,
    )


def covariate_informed_forecast(
    y: pd.Series,
    test_blocks: list[pd.DatetimeIndex],
    n_train_origins: int = 45,
    context_length: int = config.CHRONOS_CONTEXT,
    name: str = "foundation_model_covariates",
    verbose: bool = True,
) -> pd.Series:
    """Zero-shot Chronos plus a calendar-aware linear correction.

    The correction is estimated on ``n_train_origins`` 24-hour blocks that end
    before the test period, so the adaptation layer never sees a test value.
    """

    from sklearn.linear_model import RidgeCV

    pipeline = load_pipeline()
    horizon = len(test_blocks[0])

    test_start = test_blocks[0][0]
    train_y = y.loc[: test_start - pd.Timedelta(hours=1)]

    # Build the training origins backwards from the end of the training data.
    train_blocks = []
    for k in range(n_train_origins, 0, -1):
        end = train_y.index[-1] - pd.Timedelta(hours=(k - 1) * horizon)
        start = end - pd.Timedelta(hours=horizon - 1)
        block = pd.date_range(start, end, freq=config.FREQ)
        if block[0] <= train_y.index[context_length]:
            continue
        train_blocks.append(block)

    if verbose:
        print(f"Fitting Chronos adaptation layer on {len(train_blocks)} training origins")

    rows, targets = [], []
    for block in train_blocks:
        history = train_y.loc[: block[0] - pd.Timedelta(hours=1)]
        forecast = forecast_block(history, block, pipeline=pipeline, context_length=context_length)

        rows.append(_calendar_design(block, forecast["median"].to_numpy()))
        targets.append(train_y.loc[block])

    X = pd.concat(rows)
    target = np.log1p(pd.concat(targets))
    X = X.assign(chronos=np.log1p(X["chronos"]))

    ridge = RidgeCV(alphas=np.logspace(-3, 3, 13))
    ridge.fit(X, target)

    test_rows = []
    for block in test_blocks:
        history = y.loc[: block[0] - pd.Timedelta(hours=1)]
        forecast = forecast_block(history, block, pipeline=pipeline, context_length=context_length)
        design = _calendar_design(block, forecast["median"].to_numpy())
        design = design.assign(chronos=np.log1p(design["chronos"]))
        test_rows.append(design)

    X_test = pd.concat(test_rows)
    preds = np.clip(np.expm1(ridge.predict(X_test)), 0, None)

    series = pd.Series(preds, index=X_test.index, name=name)

    return series


def fallback_forecast(
    y: pd.Series, blocks: list[pd.DatetimeIndex], name: str = "foundation_model"
) -> pd.Series:
    """Seasonal naive stand-in used only if Chronos cannot be loaded."""

    from .benchmarks import seasonal_naive_forecast

    print(
        "WARNING: the foundation model is unavailable, so the daily seasonal "
        "naive forecast is being substituted. Results labelled "
        "'foundation_model' are NOT a foundation-model forecast."
    )

    parts = [
        seasonal_naive_forecast(
            y.loc[: block[0] - pd.Timedelta(hours=1)], block, config.DAILY_PERIOD
        )
        for block in blocks
    ]

    series = pd.concat(parts)
    series.name = name

    return series
