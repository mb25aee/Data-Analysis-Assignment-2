"""Re-score the saved forecasts without refitting any model.

    python scripts/evaluate_models.py

Reads ``outputs/forecasts/all_forecasts.csv`` and rewrites the metric tables.
Useful when only the evaluation code has changed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from city_power import config, data, evaluation  # noqa: E402


def main() -> None:
    path = config.FORECAST_DIR / "all_forecasts.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found - run scripts/run_pipeline.py first")

    forecasts = pd.read_csv(path, index_col=0, parse_dates=True)
    actual = forecasts["actual"]

    hourly = data.load_hourly()
    train, _ = data.train_test_split(hourly)
    y_train = train[config.TARGET]

    metrics = evaluation.build_metric_table(forecasts, actual, y_train)
    reference = evaluation.strongest_benchmark(metrics)

    print(f"\nStrongest benchmark: {reference}\n")
    print(metrics.round(3).to_string(index=False))

    dm = evaluation.pairwise_dm_table(forecasts, actual, reference=reference)
    print(f"\nDiebold-Mariano tests against {reference} "
          "(negative mean difference = the model is more accurate)\n")
    print(dm.round(4).to_string(index=False))

    by_horizon = evaluation.errors_by_horizon(forecasts, actual)
    print("\nMAE by lead time (first and last few hours)\n")
    print(pd.concat([by_horizon.head(3), by_horizon.tail(3)]).round(2).to_string())

    metrics.to_csv(config.METRICS_DIR / "model_comparison.csv", index=False)
    dm.to_csv(config.METRICS_DIR / "diebold_mariano.csv", index=False)
    by_horizon.round(3).to_csv(config.METRICS_DIR / "errors_by_horizon.csv")

    print(f"\nMetric tables rewritten in {config.METRICS_DIR}")


if __name__ == "__main__":
    main()
