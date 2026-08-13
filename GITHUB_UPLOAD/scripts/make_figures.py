"""Rebuild every figure from the saved artefacts, without refitting any model.

    python scripts/make_figures.py

Reads the CSV files written by ``run_pipeline.py`` (forecasts, intervals,
metrics, importances) and regenerates the figures in ``outputs/figures`` and
``reports/figures``.  Useful when only the plotting code has changed - the
SARIMA fits are by far the most expensive part of the pipeline and there is no
reason to repeat them to restyle a chart.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from city_power import config, data, evaluation, plotting  # noqa: E402


def _read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"  skipped (missing): {path.name}")
        return None
    return pd.read_csv(path, index_col=0, parse_dates=True)


def main() -> None:
    config.ensure_dirs()

    print("exploratory figures")
    from city_power import data as _data
    from city_power.pipeline import run_eda

    run_eda(_data.load_hourly(), _data.load_raw())

    forecasts = _read(config.FORECAST_DIR / "all_forecasts.csv")
    if forecasts is None:
        raise SystemExit("run scripts/run_pipeline.py first")

    actual = forecasts["actual"]

    hourly = data.load_hourly()
    train, test = data.train_test_split(hourly)
    y_train = train[config.TARGET]

    metrics = evaluation.build_metric_table(forecasts, actual, y_train)

    headline = [
        c
        for c in ["seasonal_naive_weekly", "sarima", "feature_model", "foundation_model"]
        if c in forecasts.columns
    ]

    print("forecast figures")
    plotting.save(
        plotting.plot_forecast_comparison(y_train, actual, forecasts, columns=headline),
        "forecast_comparison.png",
    )

    zoom = actual.index[-4 * config.HORIZON :]
    plotting.save(
        plotting.plot_forecast_comparison(
            y_train,
            actual.loc[zoom],
            forecasts.loc[zoom],
            columns=headline,
            context_days=2,
            title="Forecasts over the final four days of the test period",
        ),
        "forecast_comparison_zoom.png",
    )

    plotting.save(plotting.plot_forecast_panels(actual, forecasts), "forecast_panels.png")

    print("metric figures")
    plotting.save(plotting.plot_metric_bars(metrics, "MASE"), "model_comparison_mase.png")
    plotting.save(plotting.plot_metric_bars(metrics, "MAE"), "model_comparison_mae.png")

    ranked = [m for m in metrics.sort_values("MAE")["model"] if m in forecasts.columns][:5]
    plotting.save(
        plotting.plot_error_diagnostics(actual, forecasts, ranked), "error_diagnostics.png"
    )

    print("interval figures")
    sarima_intervals = _read(config.FORECAST_DIR / "sarima_intervals.csv")
    if sarima_intervals is not None:
        fig, coverage = plotting.plot_interval_coverage(actual, sarima_intervals, label="SARIMA")
        plotting.save(fig, "sarima_interval_coverage.png")
        print(f"  SARIMA 95% interval coverage: {coverage:.1f}%")

        last_block = actual.index[-config.HORIZON :]
        history = pd.concat([y_train, actual]).loc[: last_block[0] - pd.Timedelta(hours=1)]
        plotting.save(
            plotting.plot_single_day_forecast(
                history,
                actual.loc[last_block],
                forecasts.loc[last_block, headline],
                intervals=sarima_intervals.loc[last_block],
            ),
            "final_24h_forecast.png",
        )

    chronos_intervals = _read(config.FORECAST_DIR / "chronos_intervals.csv")
    if chronos_intervals is not None:
        chronos_intervals = chronos_intervals.assign(mean=chronos_intervals["median"])
        fig, coverage = plotting.plot_interval_coverage(
            actual, chronos_intervals, label="Chronos (10-90% band)", level=0.8
        )
        plotting.save(fig, "chronos_interval_coverage.png")
        print(f"  Chronos 80% interval coverage: {coverage:.1f}%")

    print("feature figures")
    importance_path = config.METRICS_DIR / "feature_importance.csv"
    if importance_path.exists():
        importances = pd.read_csv(importance_path)
        plotting.save(
            plotting.plot_feature_importance(
                importances.head(25), title="XGBoost feature importance (operational model)"
            ),
            "feature_importance.png",
        )

        groups = pd.read_csv(config.METRICS_DIR / "feature_importance_groups.csv")
        plotting.save(plotting.plot_group_importance(groups), "feature_importance_groups.png")

    ablation_path = config.METRICS_DIR / "feature_ablation.csv"
    if ablation_path.exists():
        ablation = pd.read_csv(ablation_path)
        plotting.save(
            plotting.plot_ablation(ablation, evaluation.benchmark_baseline(metrics)),
            "feature_ablation.png",
        )

    print(f"\nfigures written to {config.FIGURE_DIR} and mirrored into {config.REPORT_FIGURE_DIR}")


if __name__ == "__main__":
    main()
