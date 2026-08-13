"""All figures produced by the project.

Every function returns a matplotlib figure so that notebooks can display it and
the pipeline can save it.  Figures are deliberately plain: one idea per panel,
readable axis labels, and a caption-friendly title.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

from . import config

# Figures are printed at roughly 6.8 inches wide in the report, so a figure
# authored 13 inches wide loses about half its scale and its labels end up
# near 5pt.  Everything here is therefore drawn on a smaller canvas with
# larger relative type and heavier lines, which keeps text at roughly 8pt and
# lines clearly visible once the figure is placed in the document.
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": config.DPI,
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "figure.titlesize": 15,
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def save(fig, path, also_report: bool = True) -> None:
    """Write a figure to ``outputs/figures`` and mirror it into ``reports``."""

    path = config.FIGURE_DIR / path if not str(path).startswith(str(config.FIGURE_DIR)) else path
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")

    if also_report:
        mirror = config.REPORT_FIGURE_DIR / path.name
        mirror.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(mirror, bbox_inches="tight")

    plt.close(fig)


# ------------------------------------------------------------------
# Exploratory figures
# ------------------------------------------------------------------


def plot_series_overview(hourly: pd.Series, raw: pd.Series | None = None):
    """Whole series, a two-week zoom, and the marginal distribution."""

    fig, axes = plt.subplots(3, 1, figsize=(11, 5.6))

    axes[0].plot(hourly.index, hourly.to_numpy(), lw=0.7, color="#1f77b4")
    axes[0].set_title("Hourly mean appliance energy use, full sample")
    axes[0].set_ylabel("Wh (hourly mean)")
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axes[0].xaxis.set_major_locator(locator)
    axes[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    zoom = hourly.loc[hourly.index[-14 * 24] :]
    axes[1].plot(zoom.index, zoom.to_numpy(), lw=1.2, color="#d62728")
    axes[1].set_title("Final 14 days (the test period)")
    axes[1].set_ylabel("Wh")
    axes[1].xaxis.set_major_locator(mdates.DayLocator(interval=3))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

    axes[2].hist(hourly.to_numpy(), bins=60, color="#7f7f7f", edgecolor="white")
    axes[2].set_title("Marginal distribution of the hourly target (right-skewed)")
    axes[2].set_xlabel("Appliance energy use (Wh)")
    axes[2].set_ylabel("count")
    axes[2].grid(axis="x", alpha=0)

    fig.tight_layout()

    return fig


def plot_raw_vs_hourly(raw: pd.Series, hourly: pd.Series, days: int = 3):
    """Show what the 10-minute to hourly aggregation does to the signal."""

    end = hourly.index[-1]
    start = end - pd.Timedelta(days=days)

    fig, ax = plt.subplots(figsize=config.FIGSIZE_WIDE)

    ax.plot(
        raw.loc[start:end].index,
        raw.loc[start:end].to_numpy(),
        lw=0.8,
        alpha=0.55,
        color="#999999",
        label="10-minute observations",
    )
    ax.plot(
        hourly.loc[start:end].index,
        hourly.loc[start:end].to_numpy(),
        lw=2.0,
        color="#d62728",
        label="hourly mean",
    )

    ax.set_title(f"Effect of hourly aggregation (last {days} days)")
    ax.set_ylabel("Appliance energy use (Wh)")
    ax.legend()
    fig.tight_layout()

    return fig


def plot_seasonal_profiles(profiles: dict[str, pd.Series]):
    """Average load by hour of day, day of week and month."""

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))

    hour = profiles["hour"]
    axes[0].plot(hour.index, hour.to_numpy(), marker="o", color="#1f77b4")
    if "hour_std" in profiles:
        std = profiles["hour_std"]
        axes[0].fill_between(
            hour.index,
            hour.to_numpy() - std.to_numpy(),
            hour.to_numpy() + std.to_numpy(),
            alpha=0.15,
            color="#1f77b4",
        )
    axes[0].set_title("Mean load by hour of day (+/- 1 sd)")
    axes[0].set_xlabel("hour")
    axes[0].set_ylabel("Wh")

    dow = profiles["dayofweek"]
    labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[1].bar(dow.index, dow.to_numpy(), color="#2ca02c")
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels(labels)
    axes[1].set_title("Mean load by day of week")

    month = profiles["month"]
    axes[2].bar(month.index, month.to_numpy(), color="#ff7f0e")
    axes[2].set_title("Mean load by month")
    axes[2].set_xlabel("month")

    fig.tight_layout()

    return fig


def plot_weekly_heatmap(y: pd.Series):
    """Hour-of-day by day-of-week heat map of the mean load."""

    frame = pd.DataFrame({"y": y, "hour": y.index.hour, "dow": y.index.dayofweek})
    grid = frame.pivot_table(index="hour", columns="dow", values="y", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(grid.to_numpy(), aspect="auto", origin="lower", cmap="magma")

    ax.set_xticks(range(7))
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_yticks(range(0, 24, 2))
    ax.set_ylabel("hour of day")
    ax.set_title("Mean appliance energy use by hour and weekday")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Wh")

    fig.tight_layout()

    return fig


def plot_stl(y: pd.Series, period: int = config.DAILY_PERIOD, days: int = 21):
    """STL decomposition into trend, daily seasonal and remainder."""

    subset = y.iloc[-days * 24 :]
    stl = STL(subset, period=period, robust=True).fit()

    fig, axes = plt.subplots(4, 1, figsize=(11, 5.6), sharex=True)

    axes[0].plot(subset.index, subset.to_numpy(), lw=1.0, color="#111111")
    axes[0].set_ylabel("observed")
    axes[1].plot(subset.index, stl.trend, lw=1.5, color="#d62728")
    axes[1].set_ylabel("trend")
    axes[2].plot(subset.index, stl.seasonal, lw=1.0, color="#1f77b4")
    axes[2].set_ylabel("daily\nseasonal")
    axes[3].plot(subset.index, stl.resid, lw=0.8, color="#7f7f7f")
    axes[3].set_ylabel("remainder")

    strength = 1 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid)
    axes[0].set_title(
        f"STL decomposition, period = {period} h "
        f"(seasonal strength = {max(0.0, strength):.2f})"
    )

    fig.tight_layout()

    return fig, stl


def plot_acf_pacf(y: pd.Series, lags: int = 72, title: str = ""):
    """ACF and PACF side by side."""

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))

    plot_acf(y.dropna(), lags=lags, ax=axes[0], zero=False)
    axes[0].set_title(f"ACF {title}".strip())

    plot_pacf(y.dropna(), lags=lags, ax=axes[1], zero=False, method="ywm")
    axes[1].set_title(f"PACF {title}".strip())

    fig.tight_layout()

    return fig


def plot_differencing(y: pd.Series, lags: int = 72):
    """Level, first difference and seasonal difference with their ACFs."""

    variants = {
        "level": y,
        "first difference": y.diff(),
        "seasonal difference (lag 24)": y.diff(config.DAILY_PERIOD),
    }

    fig, axes = plt.subplots(3, 2, figsize=(11, 5.6))

    for row, (name, series) in enumerate(variants.items()):
        series = series.dropna()
        axes[row, 0].plot(series.index[-14 * 24 :], series.to_numpy()[-14 * 24 :], lw=0.8)
        axes[row, 0].set_ylabel(name, fontsize=11)
        if row == 0:
            axes[row, 0].set_title("Series (final 14 days)")

        plot_acf(series, lags=lags, ax=axes[row, 1], zero=False)
        axes[row, 1].set_title("ACF" if row == 0 else "")

    fig.tight_layout()

    return fig


def plot_correlation_heatmap(df: pd.DataFrame, columns: list[str]):
    """Correlation of the target with the sensor and weather columns."""

    corr = df[columns].corr()

    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels(columns, rotation=90, fontsize=9)
    ax.set_yticks(range(len(columns)))
    ax.set_yticklabels(columns, fontsize=9)
    ax.set_title("Correlation matrix: target, indoor sensors and weather")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()

    return fig


def plot_target_correlations(df: pd.DataFrame, target: str = config.TARGET, top_n: int = 20):
    """Bar chart of the strongest linear correlations with the target."""

    corr = df.corr(numeric_only=True)[target].drop(target)
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index).head(top_n)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colours = ["#d62728" if v < 0 else "#2ca02c" for v in corr]
    ax.barh(corr.index[::-1], corr.to_numpy()[::-1], color=colours[::-1])

    ax.set_title(f"Correlation with {target} (top {top_n} by magnitude)")
    ax.set_xlabel("Pearson r")

    fig.tight_layout()

    return fig


# ------------------------------------------------------------------
# Forecast figures
# ------------------------------------------------------------------


def plot_forecast_comparison(
    train: pd.Series,
    actual: pd.Series,
    forecasts: pd.DataFrame,
    context_days: int = 5,
    title: str = "Forecasts over the 14-day test period",
    columns: list[str] | None = None,
):
    """Actuals versus every model over the whole test period."""

    columns = columns or [c for c in forecasts.columns if c != "actual"]

    fig, ax = plt.subplots(figsize=(11, 4.6))

    context = train.iloc[-context_days * 24 :]
    ax.plot(context.index, context.to_numpy(), color="#555555", lw=1.0, label="training data")
    ax.plot(actual.index, actual.to_numpy(), color="#111111", lw=2.0, label="actual")

    for col in columns:
        ax.plot(
            forecasts.index,
            forecasts[col].to_numpy(),
            lw=1.2,
            alpha=0.85,
            label=col,
            color=config.MODEL_COLOURS.get(col),
        )

    ax.axvline(actual.index[0], color="#000000", ls="--", lw=1, alpha=0.6)
    ax.set_title(title)
    ax.set_ylabel("Appliance energy use (Wh)")
    ax.set_xlabel("date")
    ax.legend(ncol=3, fontsize=10)

    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

    fig.tight_layout()

    return fig


def plot_forecast_panels(actual: pd.Series, forecasts: pd.DataFrame, columns: list[str] | None = None):
    """One small panel per model - easier to read than a single crowded axis."""

    columns = columns or [c for c in forecasts.columns if c != "actual"]

    n = len(columns)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(11, 1.45 * nrows), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, columns):
        ax.plot(actual.index, actual.to_numpy(), color="#111111", lw=1.1, label="actual")
        ax.plot(
            forecasts.index,
            forecasts[col].to_numpy(),
            lw=1.3,
            color=config.MODEL_COLOURS.get(col, "#1f77b4"),
            label="forecast",
        )
        ax.set_title(col, fontsize=12)

        # Full timestamps collide badly in a small panel, so show one short
        # label every four days.
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

    axes[0].legend(fontsize=10, loc="upper left", ncol=2)

    for ax in axes[len(columns) :]:
        ax.set_visible(False)

    fig.suptitle("Actual (black) versus forecast, by model, over the 14-day test period", y=1.01)
    fig.tight_layout()

    return fig


def plot_single_day_forecast(
    history: pd.Series,
    actual: pd.Series,
    forecasts: pd.DataFrame,
    intervals: pd.DataFrame | None = None,
    interval_label: str = "SARIMA 95% interval",
    context_hours: int = 72,
    title: str = "24-hour-ahead forecast from the final origin",
):
    """Zoom on one 24-hour block, with a prediction interval if supplied."""

    fig, ax = plt.subplots(figsize=config.FIGSIZE_WIDE)

    context = history.iloc[-context_hours:]
    ax.plot(context.index, context.to_numpy(), color="#555555", lw=1.2, label="history")
    ax.plot(actual.index, actual.to_numpy(), color="#111111", lw=2.2, label="actual")

    if intervals is not None:
        ax.fill_between(
            intervals.index,
            intervals["lower"].to_numpy(),
            intervals["upper"].to_numpy(),
            color="#d62728",
            alpha=0.15,
            label=interval_label,
        )

    for col in forecasts.columns:
        if col == "actual":
            continue
        ax.plot(
            forecasts.index,
            forecasts[col].to_numpy(),
            lw=1.6,
            label=col,
            color=config.MODEL_COLOURS.get(col),
        )

    ax.axvline(actual.index[0], color="#000000", ls="--", lw=1, alpha=0.6)
    ax.set_title(title)
    ax.set_ylabel("Appliance energy use (Wh)")
    ax.legend(ncol=3, fontsize=10)

    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))

    fig.tight_layout()

    return fig


def plot_metric_bars(metrics: pd.DataFrame, metric: str = "MASE"):
    """Ranked bar chart of one accuracy metric."""

    table = metrics.sort_values(metric)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    colours = [config.MODEL_COLOURS.get(m, "#1f77b4") for m in table["model"]]
    ax.barh(table["model"][::-1], table[metric].to_numpy()[::-1], color=colours[::-1])

    if metric == "MASE":
        ax.axvline(1.0, color="#d62728", ls="--", lw=1)
        ax.text(1.01, -0.4, "MASE = 1: in-sample seasonal naive", fontsize=11, color="#d62728")

    ax.set_xlabel(metric)
    ax.set_title(f"Model comparison on the 14-day test period ({metric}, lower is better)")

    fig.tight_layout()

    return fig


def plot_error_diagnostics(actual: pd.Series, forecasts: pd.DataFrame, models: list[str]):
    """Four-panel error analysis: by lead time, by hour, distribution, scatter."""

    from .evaluation import errors_by_horizon, errors_by_hour_of_day

    subset = forecasts[models]

    by_h = errors_by_horizon(subset, actual)
    by_hour = errors_by_hour_of_day(subset, actual)

    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6))

    for col in models:
        axes[0, 0].plot(
            by_h.index, by_h[col].to_numpy(), marker="o", ms=3, label=col,
            color=config.MODEL_COLOURS.get(col),
        )
    axes[0, 0].set_title("Mean absolute error by lead time")
    axes[0, 0].set_xlabel("hours ahead of the forecast origin")
    axes[0, 0].set_ylabel("MAE (Wh)")
    axes[0, 0].legend(fontsize=10)

    for col in models:
        axes[0, 1].plot(
            by_hour.index, by_hour[col].to_numpy(), marker="o", ms=3, label=col,
            color=config.MODEL_COLOURS.get(col),
        )
    axes[0, 1].set_title("Mean absolute error by hour of day")
    axes[0, 1].set_xlabel("hour of day being predicted")
    axes[0, 1].set_ylabel("MAE (Wh)")

    for col in models:
        errors = (forecasts[col] - actual).dropna()
        axes[1, 0].hist(
            errors.to_numpy(), bins=40, histtype="step", lw=1.5, label=col,
            color=config.MODEL_COLOURS.get(col),
        )
    axes[1, 0].axvline(0, color="#000000", lw=1)
    axes[1, 0].set_title("Forecast error distribution")
    axes[1, 0].set_xlabel("forecast - actual (Wh)")

    best = models[0]
    axes[1, 1].scatter(actual.to_numpy(), forecasts[best].to_numpy(), s=10, alpha=0.5,
                       color=config.MODEL_COLOURS.get(best, "#1f77b4"))
    lims = [0, float(max(actual.max(), forecasts[best].max()))]
    axes[1, 1].plot(lims, lims, color="#d62728", ls="--", lw=1)
    axes[1, 1].set_title(f"Predicted versus actual ({best})")
    axes[1, 1].set_xlabel("actual (Wh)")
    axes[1, 1].set_ylabel("predicted (Wh)")

    fig.tight_layout()

    return fig


def plot_residual_diagnostics(residuals: pd.Series, lags: int = 72, title: str = "SARIMA residuals"):
    """Residual series, ACF, histogram and Q-Q plot."""

    import scipy.stats as stats

    residuals = residuals.dropna()

    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6))

    axes[0, 0].plot(residuals.index, residuals.to_numpy(), lw=0.6, color="#7f7f7f")
    axes[0, 0].axhline(0, color="#d62728", lw=1)
    axes[0, 0].set_title(f"{title}: time plot")
    locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
    axes[0, 0].xaxis.set_major_locator(locator)
    axes[0, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    plot_acf(residuals, lags=lags, ax=axes[0, 1], zero=False)
    axes[0, 1].set_title(f"{title}: ACF")

    axes[1, 0].hist(residuals.to_numpy(), bins=60, color="#1f77b4", edgecolor="white", density=True)
    grid = np.linspace(residuals.min(), residuals.max(), 200)
    axes[1, 0].plot(
        grid,
        stats.norm.pdf(grid, residuals.mean(), residuals.std()),
        color="#d62728",
        lw=1.5,
        label="normal fit",
    )
    axes[1, 0].set_title(f"{title}: distribution")
    axes[1, 0].legend(fontsize=10)

    stats.probplot(residuals.to_numpy(), dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title(f"{title}: normal Q-Q plot")
    axes[1, 1].get_lines()[0].set_markersize(3)

    fig.tight_layout()

    return fig


def plot_feature_importance(importances: pd.DataFrame, top_n: int = 20, title: str | None = None):
    """Horizontal bar chart of the strongest features."""

    table = importances.head(top_n)

    palette = {
        "calendar": "#ff7f0e",
        "target_lags": "#1f77b4",
        "target_rolling": "#2ca02c",
        "sensor_lagged": "#9467bd",
        "weather_lagged": "#8c564b",
        "sensor_realised": "#e377c2",
        "weather_realised": "#7f7f7f",
    }
    colours = [palette.get(g, "#1f77b4") for g in table["group"]]

    fig, ax = plt.subplots(figsize=(8.5, 0.30 * len(table) + 1.6))
    ax.barh(table["feature"][::-1], table["importance"].to_numpy()[::-1], color=colours[::-1])
    ax.set_xlabel("importance")
    ax.set_title(title or f"Feature importance (top {len(table)})")

    handles = [
        plt.Line2D([0], [0], color=colour, lw=6, label=group)
        for group, colour in palette.items()
        if group in set(table["group"])
    ]
    ax.legend(handles=handles, fontsize=10, loc="lower right")

    fig.tight_layout()

    return fig


def plot_group_importance(groups: pd.DataFrame):
    """Total importance by feature family."""

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.bar(groups["group"], groups["importance"], color="#1f77b4")
    ax.set_ylabel("summed importance")
    ax.set_title("Importance by feature family")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    fig.tight_layout()

    return fig


def plot_ablation(ablation: pd.DataFrame, benchmark_mae: float | None = None):
    """Accuracy as feature families are added one at a time."""

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(range(len(ablation)), ablation["MAE"], marker="o", color="#2ca02c", lw=2)

    if benchmark_mae is not None:
        ax.axhline(
            benchmark_mae, color="#d62728", ls="--", lw=1.2, label="best benchmark MAE"
        )
        ax.legend(fontsize=10)

    ax.set_xticks(range(len(ablation)))
    ax.set_xticklabels(ablation["model"], rotation=18, ha="right", fontsize=11)
    ax.set_ylabel("test MAE (Wh)")
    ax.set_title("Does each feature family help? (nested feature sets)")

    fig.tight_layout()

    return fig


def plot_interval_coverage(
    actual: pd.Series, intervals: pd.DataFrame, label: str = "SARIMA", level: float = 0.95
):
    """Prediction interval against the realised values."""

    inside = (actual >= intervals["lower"]) & (actual <= intervals["upper"])
    coverage = 100 * float(inside.mean())

    fig, ax = plt.subplots(figsize=config.FIGSIZE_WIDE)
    ax.fill_between(
        intervals.index,
        intervals["lower"].to_numpy(),
        intervals["upper"].to_numpy(),
        color="#1f77b4",
        alpha=0.2,
        label=f"{int(level * 100)}% interval",
    )
    ax.plot(intervals.index, intervals["mean"].to_numpy(), color="#1f77b4", lw=1.4, label="forecast")
    ax.plot(actual.index, actual.to_numpy(), color="#111111", lw=1.4, label="actual")
    ax.scatter(
        actual.index[~inside],
        actual.to_numpy()[~inside],
        color="#d62728",
        s=18,
        zorder=5,
        label="outside the interval",
    )

    ax.set_title(
        f"{label} prediction intervals: empirical coverage {coverage:.1f}% "
        f"(nominal {int(level * 100)}%)"
    )
    ax.set_ylabel("Appliance energy use (Wh)")
    ax.legend(fontsize=10, ncol=4)

    fig.tight_layout()

    return fig, coverage
