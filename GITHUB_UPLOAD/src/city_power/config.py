"""Central configuration for the city distribution zone demand project.

Every path, constant and modelling switch lives here so the whole study can be
reproduced, or altered, from a single file.
"""

from pathlib import Path

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
MODEL_DIR = OUTPUT_DIR / "model_objects"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_FIGURE_DIR = REPORT_DIR / "figures"

ALL_DIRS = [
    RAW_DIR,
    INTERIM_DIR,
    PROCESSED_DIR,
    FIGURE_DIR,
    FORECAST_DIR,
    METRICS_DIR,
    MODEL_DIR,
    REPORT_DIR,
    REPORT_FIGURE_DIR,
]


def ensure_dirs() -> None:
    """Create every output directory used by the project."""
    for path in ALL_DIRS:
        path.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/849/"
    "power+consumption+of+tetouan+city.zip"
)

RAW_FILE = RAW_DIR / "tetouan_city_power.csv"
HOURLY_FILE = PROCESSED_DIR / "city_power_hourly.csv"

TARGET = "zone1"
DATE_COL = "datetime"

RENAME = {
    "Temperature": "temperature",
    "Humidity": "humidity",
    "Wind Speed": "wind_speed",
    "general diffuse flows": "diffuse_flows_general",
    "diffuse flows": "diffuse_flows",
    "Zone 1 Power Consumption": "zone1",
    "Zone 2  Power Consumption": "zone2",
    "Zone 3  Power Consumption": "zone3",
}

# The readings arrive every ten minutes and are averaged to hourly.
RAW_FREQ = "10min"

# How the hourly series was produced, for the run summary and the report.
FREQUENCY_DESCRIPTION = "hourly (mean of six 10-minute readings)"

FREQ = "h"

# Electrical process measurements recorded alongside the target. None of
# these is known at the forecast origin.
WEATHER_COLS = [
    "temperature",
    "humidity",
    "wind_speed",
    "diffuse_flows_general",
    "diffuse_flows",
]
# Operating state indicators derived from the supplied load classification.
# The other two supply zones are measured at the same instant, so they are
# unknown at the forecast origin and belong with the conditional covariates.
CATEGORICAL_COLS = ["zone2", "zone3"]
# Week status is a calendar fact, so it is genuinely known in advance.
CALENDAR_COLS: list[str] = []
# CO2 is computed directly from consumption, so keeping it would hand the
# model the answer. NSM is seconds from midnight, which the calendar features
# already encode.
LEAKY_COLS: list[str] = []
DROP_COLS: list[str] = []

# ------------------------------------------------------------------
# Forecasting design
# ------------------------------------------------------------------

DAILY_PERIOD = 24
WEEKLY_PERIOD = 168

HORIZON = 24
TEST_DAYS = 14
TEST_STEPS = TEST_DAYS * DAILY_PERIOD

N_ORIGINS = TEST_DAYS

RANDOM_STATE = 0

# One year of hourly means, which is small enough to estimate on directly.
# The window is retained as a safeguard.
SARIMA_TRAIN_HOURS = 24 * 180

# ------------------------------------------------------------------
# SARIMAX search space
# ------------------------------------------------------------------

P_RANGE = range(0, 7)
D_RANGE = range(0, 3)
Q_RANGE = range(0, 7)

STAGE1_SEASONAL_ORDER = (0, 1, 0, DAILY_PERIOD)
# The seasonal search is deliberately restricted to P = 0, leaving the two
# specifications (0, 1, 0) and (0, 1, 1) at m = 24. A seasonal autoregressive
# term at a period of 24 adds 24 states to the state vector, and combined with
# the high non seasonal orders that the AIC search selects it makes each fit
# take tens of minutes. Restricting the search is a stated limitation rather
# than a silent one: the non seasonal order is still whatever the exhaustive
# 147 model search chose, and the seasonal moving average term (0, 1, 1), the
# classic airline model structure, is retained.
SEASONAL_P_RANGE = range(0, 1)
SEASONAL_D_RANGE = range(1, 2)
SEASONAL_Q_RANGE = range(0, 2)

SARIMAX_EXOG = [
    "temperature",
    "humidity",
    "wind_speed",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

# ------------------------------------------------------------------
# Foundation model
# ------------------------------------------------------------------

CHRONOS_MODEL = "amazon/chronos-bolt-small"
CHRONOS_CONTEXT = 512
CHRONOS_QUANTILES = [0.1, 0.5, 0.9]

# ------------------------------------------------------------------
# Plot style
# ------------------------------------------------------------------

FIGSIZE_WIDE = (10.5, 4.2)
FIGSIZE_SQUARE = (7, 5)
DPI = 200

MODEL_COLOURS = {
    "actual": "#111111",
    "mean": "#9e9e9e",
    "naive": "#bcbd22",
    "seasonal_naive_daily": "#1f77b4",
    "seasonal_naive_weekly": "#17becf",
    "drift": "#8c564b",
    "sarima": "#d62728",
    "sarimax_exog": "#ff7f0e",
    "feature_model": "#2ca02c",
    "feature_model_conditional": "#98df8a",
    "foundation_model": "#9467bd",
}
