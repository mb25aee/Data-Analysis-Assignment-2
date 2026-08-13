"""City distribution zone load forecasting.

A reproducible pipeline that compares benchmark forecasts, SARIMA and SARIMAX,
a feature based gradient booster and the Chronos foundation model on
the UCI Tetouan City power consumption dataset.
"""

from . import config, data, evaluation, features, plotting  # noqa: F401

__version__ = "1.0.0"

__all__ = ["config", "data", "features", "evaluation", "plotting", "models", "pipeline"]
