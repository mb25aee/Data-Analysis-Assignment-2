"""End-to-end forecasting pipeline.

Running ``python scripts/run_pipeline.py`` reproduces every number, table and
figure used in the report:

1.  download and prepare the data                     (Part 1)
2.  exploratory analysis and stationarity testing     (Part 1)
3.  define the forecasting problem                    (Part 2)
4.  benchmark forecasts                               (Part 3)
5.  SARIMA / SARIMAX with an AIC order search         (Part 4)
6.  covariate and lag feature construction            (Part 5)
7.  feature-based gradient boosting                   (Part 6)
8.  Chronos foundation model                          (Part 7)
9.  evaluation, diagnostics and comparison            (Part 8)

Evaluation design
-----------------
The final 14 days are held out.  That period is scored as 14 consecutive
24-hour forecasts: at each origin a model sees every observation up to the
origin and predicts the next 24 hours.  Every model faces exactly the same 336
target values and the same information at each origin.
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from . import config, data, evaluation, features, plotting
from .models import benchmarks, feature_models, foundation, sarimax

warnings.filterwarnings("ignore")


def _log(message: str) -> None:
    print(f"\n=== {message} ===", flush=True)


def _save_table(frame: pd.DataFrame, name: str, index: bool = False) -> None:
    path = config.METRICS_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index)
    print(f"saved {path}")


# ------------------------------------------------------------------
# Stage 1 - data and exploratory analysis
# ------------------------------------------------------------------


def run_eda(hourly: pd.DataFrame, raw: pd.DataFrame | None = None) -> dict:
    """Exploratory figures, seasonal profiles and stationarity tests."""

    _log("Part 1: exploratory analysis")

    y = hourly[config.TARGET]

    plotting.save(plotting.plot_series_overview(y), "eda_series_overview.png")

    if raw is not None:
        plotting.save(
            plotting.plot_raw_vs_hourly(raw[config.TARGET], y), "eda_raw_vs_hourly.png"
        )

    profiles = data.seasonal_profiles(hourly)
    plotting.save(plotting.plot_seasonal_profiles(profiles), "eda_seasonal_profiles.png")
    plotting.save(plotting.plot_weekly_heatmap(y), "eda_weekly_heatmap.png")

    stl_fig, stl = plotting.plot_stl(y)
    plotting.save(stl_fig, "eda_stl_decomposition.png")

    plotting.save(plotting.plot_acf_pacf(y, lags=72, title="of hourly appliance use"), "eda_acf_pacf.png")
    plotting.save(plotting.plot_differencing(y), "eda_differencing.png")

    sensor_cols = [config.TARGET] + [
        c for c in config.WEATHER_COLS + config.CATEGORICAL_COLS + config.CALENDAR_COLS
        if c in hourly.columns
    ]
    plotting.save(plotting.plot_correlation_heatmap(hourly, sensor_cols), "eda_correlation_heatmap.png")
    plotting.save(plotting.plot_target_correlations(hourly), "eda_target_correlations.png")

    stationarity = sarimax.stationarity_report(y)
    _save_table(stationarity, "stationarity_tests.csv")

    summary = data.summarise_hourly(hourly)
    _save_table(summary, "data_summary.csv", index=True)

    _save_table(
        pd.DataFrame(
            {
                "hour_of_day_mean": profiles["hour"],
                "hour_of_day_sd": profiles["hour_std"],
            }
        ),
        "hourly_profile.csv",
        index=True,
    )

    seasonal_strength = float(
        max(0.0, 1 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))
    )
    trend_strength = float(max(0.0, 1 - np.var(stl.resid) / np.var(stl.trend + stl.resid)))

    return {
        "seasonal_strength_daily": seasonal_strength,
        "trend_strength": trend_strength,
        "stationarity": stationarity,
        "profiles": profiles,
    }


# ------------------------------------------------------------------
# Stage 2 - SARIMA / SARIMAX
# ------------------------------------------------------------------


def run_sarima(
    hourly: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    blocks: list[pd.DatetimeIndex],
    grid_search: bool = True,
    with_exog: bool = True,
) -> dict:
    """Order selection, fitting, residual diagnostics and forecasting."""

    _log("Part 4: SARIMA / SARIMAX")

    # Two years of hourly data makes an exhaustive order search impractical,
    # and the opening months describe a service that was still growing
    # steeply, so the state space models are estimated on the most recent
    # window of the training data instead of all of it.  The window ends where
    # the test period begins, so appending the test blocks stays valid.
    sarima_train = data.sarima_window(train)
    y_train = sarima_train[config.TARGET]
    y = hourly[config.TARGET]

    print(
        f"SARIMA estimation window: {len(y_train)} hours "
        f"({y_train.index.min()} to {y_train.index.max()})"
    )

    if grid_search:
        stage1 = sarimax.grid_search_orders(
            y_train, cache_path=config.METRICS_DIR / "sarima_grid_stage1.csv"
        )
        _save_table(stage1.head(20), "sarima_grid_top20.csv")
        order, _ = sarimax.best_order(stage1)

        stage2 = sarimax.grid_search_seasonal(
            y_train, order, cache_path=config.METRICS_DIR / "sarima_grid_stage2.csv"
        )
        order, seasonal_order = sarimax.best_order(stage2)
    else:
        stage1 = stage2 = None
        order, seasonal_order = config.DEFAULT_ORDER, config.DEFAULT_SEASONAL_ORDER

    print(f"Selected SARIMA{order}{seasonal_order}")

    fit = sarimax.fit_or_load(
        y_train,
        order,
        seasonal_order,
        cache_path=config.MODEL_DIR / "sarima_fit.pkl",
    )
    print(fit.summary().tables[0])

    residuals = sarimax.residual_frame(fit, y_train)
    diagnostics = evaluation.residual_diagnostics(residuals)

    plotting.save(
        plotting.plot_residual_diagnostics(
            residuals, title=f"SARIMA{order}{seasonal_order} residuals"
        ),
        "residual_diagnostics.png",
    )
    plotting.save(
        plotting.plot_acf_pacf(residuals, lags=72, title="of SARIMA residuals"),
        "residual_acf.png",
    )

    point, intervals = sarimax.rolling_origin_forecast(fit, y, blocks, name="sarima")

    result = {
        "order": order,
        "seasonal_order": seasonal_order,
        "fit_summary": sarimax.summarise_fit(fit, order, seasonal_order),
        "residual_diagnostics": {
            k: v for k, v in diagnostics.items() if k != "acf"
        },
        "forecast": point,
        "intervals": intervals,
        "grid_stage1": stage1,
        "grid_stage2": stage2,
    }

    if with_exog:
        exog_all = features.add_time_features(hourly)
        exog_cols = [c for c in config.SARIMAX_EXOG if c in exog_all.columns]
        exog = exog_all[exog_cols].astype(float)

        print(f"Fitting SARIMAX with exogenous variables: {exog_cols}")

        fit_x = sarimax.fit_or_load(
            y_train,
            order,
            seasonal_order,
            exog=exog.loc[y_train.index],
            cache_path=config.MODEL_DIR / "sarimax_exog_fit.pkl",
            start_params=sarimax.warm_start_params(fit, len(exog_cols)),
        )
        point_x, intervals_x = sarimax.rolling_origin_forecast(
            fit_x, y, blocks, exog=exog, name="sarimax_exog"
        )

        result["exog_cols"] = exog_cols
        result["forecast_exog"] = point_x
        result["intervals_exog"] = intervals_x
        result["fit_summary_exog"] = sarimax.summarise_fit(fit_x, order, seasonal_order)
        result["exog_params"] = (
            fit_x.params[[p for p in fit_x.params.index if p in exog_cols]]
            .rename("coefficient")
            .to_frame()
            .assign(
                p_value=fit_x.pvalues[[p for p in fit_x.pvalues.index if p in exog_cols]]
            )
        )

    return result


# ------------------------------------------------------------------
# Stage 3 - feature-based model
# ------------------------------------------------------------------


def run_feature_model(
    hourly: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    kind: str = "xgboost",
    ablation: bool = True,
) -> dict:
    """Fit the operational and conditional gradient-boosting models."""

    _log("Parts 5 and 6: feature-based machine-learning model")

    table = features.build_feature_table(hourly)
    test_index = test.index
    actual = test[config.TARGET]
    y_train = train[config.TARGET]

    if not feature_models.HAS_XGBOOST and kind == "xgboost":
        print("xgboost unavailable, falling back to HistGradientBoostingRegressor")
        kind = "hgb"

    operational, model_op, cols_op = feature_models.fit_and_forecast(
        table, test_index, mode="operational", kind=kind
    )
    conditional, model_cond, cols_cond = feature_models.fit_and_forecast(
        table, test_index, mode="conditional", kind=kind
    )

    print(f"operational features: {len(cols_op)}, conditional features: {len(cols_cond)}")

    importances = feature_models.importance_table(model_op, table, cols_op, top_n=25)
    importances_all = feature_models.importance_table(model_op, table, cols_op, top_n=0)
    groups = feature_models.group_importance(importances_all)

    plotting.save(
        plotting.plot_feature_importance(
            importances, title="XGBoost feature importance (operational model)"
        ),
        "feature_importance.png",
    )
    plotting.save(plotting.plot_group_importance(groups), "feature_importance_groups.png")

    _save_table(importances_all, "feature_importance.csv")
    _save_table(groups, "feature_importance_groups.csv")

    result = {
        "table": table,
        "forecast": operational,
        "forecast_conditional": conditional,
        "features_operational": cols_op,
        "features_conditional": cols_cond,
        "importances": importances_all,
        "group_importance": groups,
        "model": model_op,
        "kind": kind,
    }

    try:
        intervals = feature_models.quantile_intervals(table, cols_op, test_index)
        intervals["mean"] = operational
        result["intervals"] = intervals
    except Exception as exc:  # noqa: BLE001
        print(f"quantile intervals unavailable: {exc}")

    if ablation:
        table_ablation = feature_models.run_ablation(
            table, test_index, actual, y_train, kind=kind
        )
        _save_table(table_ablation, "feature_ablation.csv")
        result["ablation"] = table_ablation

    return result


# ------------------------------------------------------------------
# Stage 4 - foundation model
# ------------------------------------------------------------------


def run_foundation(
    hourly: pd.DataFrame,
    blocks: list[pd.DatetimeIndex],
    covariate_variant: bool = True,
) -> dict:
    """Zero-shot Chronos, plus a calendar-informed adaptation of it."""

    _log("Part 7: time-series foundation model (Chronos)")

    y = hourly[config.TARGET]

    if not foundation.is_available():
        return {"forecast": foundation.fallback_forecast(y, blocks), "available": False}

    try:
        point, intervals = foundation.rolling_origin_forecast(y, blocks, verbose=False)
    except Exception as exc:  # noqa: BLE001
        print(f"Chronos failed ({exc}); falling back to seasonal naive")
        return {"forecast": foundation.fallback_forecast(y, blocks), "available": False}

    result = {
        "forecast": point,
        "intervals": intervals,
        "available": True,
        "model_name": config.CHRONOS_MODEL,
    }

    if covariate_variant:
        try:
            result["forecast_covariates"] = foundation.covariate_informed_forecast(
                y, blocks, verbose=True
            )
        except Exception as exc:  # noqa: BLE001
            print(f"covariate-informed variant skipped: {exc}")

    return result


# ------------------------------------------------------------------
# Stage 5 - evaluation
# ------------------------------------------------------------------


def evaluate_all(
    train: pd.DataFrame,
    test: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> dict:
    """Metric table, horizon/hour error profiles and Diebold-Mariano tests."""

    _log("Part 8: evaluation")

    actual = test[config.TARGET]
    y_train = train[config.TARGET]

    metrics = evaluation.build_metric_table(forecasts, actual, y_train)
    print(metrics.round(3).to_string(index=False))

    reference = evaluation.strongest_benchmark(metrics)
    dm = evaluation.pairwise_dm_table(forecasts, actual, reference=reference)

    by_horizon = evaluation.errors_by_horizon(forecasts, actual)
    by_hour = evaluation.errors_by_hour_of_day(forecasts, actual)

    _save_table(metrics, "model_comparison.csv")
    _save_table(dm, "diebold_mariano.csv")
    _save_table(by_horizon.round(3), "errors_by_horizon.csv", index=True)
    _save_table(by_hour.round(3), "errors_by_hour_of_day.csv", index=True)

    return {
        "metrics": metrics,
        "dm": dm,
        "by_horizon": by_horizon,
        "by_hour": by_hour,
        "strongest_benchmark": reference,
    }


def make_figures(
    train: pd.DataFrame,
    test: pd.DataFrame,
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    sarima_result: dict,
    feature_result: dict,
    foundation_result: dict,
) -> None:
    """Every forecast and diagnostic figure used in the report."""

    _log("Figures")

    actual = test[config.TARGET]
    y_train = train[config.TARGET]

    headline = [
        c
        for c in [
            "seasonal_naive_weekly",
            "sarima",
            "feature_model",
            "foundation_model",
        ]
        if c in forecasts.columns
    ]

    plotting.save(
        plotting.plot_forecast_comparison(y_train, actual, forecasts, columns=headline),
        "forecast_comparison.png",
    )

    # A four-day window is far easier to read than all 336 hours at once.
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

    plotting.save(plotting.plot_metric_bars(metrics, "MASE"), "model_comparison_mase.png")
    plotting.save(plotting.plot_metric_bars(metrics, "MAE"), "model_comparison_mae.png")

    ranked = metrics.sort_values("MAE")["model"].tolist()
    diagnostic_models = [m for m in ranked if m in forecasts.columns][:5]
    plotting.save(
        plotting.plot_error_diagnostics(actual, forecasts, diagnostic_models),
        "error_diagnostics.png",
    )

    # Final 24-hour forecast with intervals (Part 4 requirement).
    last_block = actual.index[-config.HORIZON :]
    history = pd.concat([y_train, actual]).loc[: last_block[0] - pd.Timedelta(hours=1)]

    plotting.save(
        plotting.plot_single_day_forecast(
            history,
            actual.loc[last_block],
            forecasts.loc[last_block, headline],
            intervals=sarima_result["intervals"].loc[last_block],
        ),
        "final_24h_forecast.png",
    )

    fig, coverage = plotting.plot_interval_coverage(
        actual, sarima_result["intervals"], label="SARIMA"
    )
    plotting.save(fig, "sarima_interval_coverage.png")
    print(f"SARIMA 95% interval coverage: {coverage:.1f}%")

    if foundation_result.get("available"):
        chronos_intervals = foundation_result["intervals"].rename(
            columns={"median": "point"}
        )
        chronos_intervals = chronos_intervals.assign(mean=chronos_intervals["point"])
        fig, chronos_coverage = plotting.plot_interval_coverage(
            actual, chronos_intervals, label="Chronos (10-90% band)", level=0.8
        )
        plotting.save(fig, "chronos_interval_coverage.png")
        print(f"Chronos 80% interval coverage: {chronos_coverage:.1f}%")

    if "ablation" in feature_result:
        benchmark_mae = evaluation.benchmark_baseline(metrics)
        plotting.save(
            plotting.plot_ablation(feature_result["ablation"], benchmark_mae),
            "feature_ablation.png",
        )


# ------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------


def run_pipeline(
    grid_search: bool = True,
    with_eda: bool = True,
    with_foundation: bool = True,
    with_ablation: bool = True,
    model_kind: str = "xgboost",
) -> dict:
    """Run the whole study and write every output to ``outputs/``."""

    started = time.time()
    config.ensure_dirs()

    _log("Part 1: data")
    raw = data.load_raw()
    raw_facts = data.describe_raw(raw)
    for key, value in raw_facts.items():
        print(f"  {key}: {value}")

    hourly = data.prepare_hourly()
    train, test = data.train_test_split(hourly)
    blocks = data.origin_schedule(test.index)

    _log("Part 2: forecasting problem")
    design = {
        "target": config.TARGET,
        "frequency": config.FREQUENCY_DESCRIPTION,
        "n_observations": int(len(hourly)),
        "sample_start": str(hourly.index.min()),
        "sample_end": str(hourly.index.max()),
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "test_start": str(test.index.min()),
        "test_end": str(test.index.max()),
        "horizon_hours": config.HORIZON,
        "n_forecast_origins": len(blocks),
        "metrics": ["MAE", "RMSE", "MASE", "Bias", "sMAPE"],
        "mase_scaling": "in-sample daily seasonal naive MAE on the training set",
    }
    for key, value in design.items():
        print(f"  {key}: {value}")

    eda = run_eda(hourly, raw) if with_eda else {}

    _log("Part 3: benchmark models")
    forecast_frame = benchmarks.run_all_benchmarks(hourly[config.TARGET], blocks)
    print(f"  {forecast_frame.shape[1]} benchmark forecasts over {len(blocks)} origins")

    sarima_result = run_sarima(hourly, train, test, blocks, grid_search=grid_search)
    forecast_frame["sarima"] = sarima_result["forecast"]
    if "forecast_exog" in sarima_result:
        forecast_frame["sarimax_exog"] = sarima_result["forecast_exog"]

    feature_result = run_feature_model(
        hourly, train, test, kind=model_kind, ablation=with_ablation
    )
    forecast_frame["feature_model"] = feature_result["forecast"]
    forecast_frame["feature_model_conditional"] = feature_result["forecast_conditional"]

    foundation_result = (
        run_foundation(hourly, blocks) if with_foundation else {"available": False}
    )
    if "forecast" in foundation_result:
        forecast_frame["foundation_model"] = foundation_result["forecast"]
    if "forecast_covariates" in foundation_result:
        forecast_frame["foundation_model_covariates"] = foundation_result["forecast_covariates"]

    forecast_frame = forecast_frame.reindex(test.index)
    forecast_frame.insert(0, "actual", test[config.TARGET])

    results = evaluate_all(train, test, forecast_frame)

    make_figures(
        train,
        test,
        forecast_frame,
        results["metrics"],
        sarima_result,
        feature_result,
        foundation_result,
    )

    # ------------------------------------------------------------------
    # Persist outputs
    # ------------------------------------------------------------------

    forecast_frame.to_csv(config.FORECAST_DIR / "all_forecasts.csv")
    print(f"saved {config.FORECAST_DIR / 'all_forecasts.csv'}")

    sarima_result["intervals"].to_csv(config.FORECAST_DIR / "sarima_intervals.csv")
    if foundation_result.get("available"):
        foundation_result["intervals"].to_csv(config.FORECAST_DIR / "chronos_intervals.csv")
    if "intervals" in feature_result:
        feature_result["intervals"].to_csv(config.FORECAST_DIR / "feature_model_intervals.csv")

    summary = {
        "design": design,
        "raw_facts": {k: str(v) for k, v in raw_facts.items()},
        "sarima": sarima_result["fit_summary"],
        "sarima_residual_diagnostics": sarima_result["residual_diagnostics"],
        "strongest_benchmark": results["strongest_benchmark"],
        "foundation_model": foundation_result.get("model_name", "unavailable"),
        "feature_model_kind": feature_result["kind"],
        "n_operational_features": len(feature_result["features_operational"]),
        "n_conditional_features": len(feature_result["features_conditional"]),
        "seasonal_strength_daily": eda.get("seasonal_strength_daily"),
        "trend_strength": eda.get("trend_strength"),
        "runtime_seconds": round(time.time() - started, 1),
        "metrics": results["metrics"].to_dict(orient="records"),
    }

    with open(config.METRICS_DIR / "run_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)

    _log(f"Pipeline finished in {summary['runtime_seconds']} s")

    return {
        "hourly": hourly,
        "train": train,
        "test": test,
        "forecasts": forecast_frame,
        "results": results,
        "sarima": sarima_result,
        "features": feature_result,
        "foundation": foundation_result,
        "eda": eda,
        "summary": summary,
    }
