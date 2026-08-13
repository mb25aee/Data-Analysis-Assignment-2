"""SARIMA / SARIMAX modelling (Part 4 of the assignment).

Workflow
--------
1. Test the series for non-stationarity (ADF and KPSS, on the level, the first
   difference and the seasonal difference).
2. Search the (p, d, q) grid required by the brief - p = 0...6, d = 0...2,
   q = 0...6 - by AIC, holding one seasonal difference in place so that the
   daily cycle cannot masquerade as non-stationarity.
3. Search a small seasonal grid around the winning non-seasonal order.
4. Refit the chosen specification, inspect the residuals, and forecast 24 hours
   ahead with prediction intervals.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

from .. import config

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------
# Stationarity
# ------------------------------------------------------------------


def adf_test(series: pd.Series, name: str = "series") -> dict:
    """Augmented Dickey-Fuller test.  H0: a unit root is present."""

    series = pd.Series(series).dropna()
    stat, pvalue, used_lag, nobs, crit, _ = adfuller(series, autolag="AIC")

    return {
        "series": name,
        "test": "ADF",
        "statistic": float(stat),
        "p_value": float(pvalue),
        "used_lag": int(used_lag),
        "n_obs": int(nobs),
        "crit_5%": float(crit["5%"]),
        "conclusion": "stationary" if pvalue < 0.05 else "non-stationary",
    }


def kpss_test(series: pd.Series, name: str = "series") -> dict:
    """KPSS test.  H0: the series is (trend) stationary - the mirror of ADF."""

    series = pd.Series(series).dropna()
    stat, pvalue, lags, crit = kpss(series, regression="c", nlags="auto")

    return {
        "series": name,
        "test": "KPSS",
        "statistic": float(stat),
        "p_value": float(pvalue),
        "used_lag": int(lags),
        "n_obs": int(len(series)),
        "crit_5%": float(crit["5%"]),
        "conclusion": "stationary" if pvalue > 0.05 else "non-stationary",
    }


def stationarity_report(y: pd.Series) -> pd.DataFrame:
    """Run both tests on the level, first difference and seasonal difference."""

    variants = {
        "level": y,
        "first difference": y.diff(),
        "seasonal difference (24)": y.diff(config.DAILY_PERIOD),
        "seasonal + first difference": y.diff(config.DAILY_PERIOD).diff(),
    }

    rows = []
    for name, series in variants.items():
        rows.append(adf_test(series, name))
        rows.append(kpss_test(series, name))

    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Order selection
# ------------------------------------------------------------------


def _fit_once(
    y: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    exog: pd.DataFrame | None = None,
) -> dict:
    """Fit one specification and return its information criteria."""

    try:
        model = SARIMAX(
            y,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            trend="n",
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit = model.fit(disp=False, maxiter=100)

        aic = float(fit.aic)
        if not np.isfinite(aic):
            raise ValueError("non-finite AIC")

        return {
            "p": order[0],
            "d": order[1],
            "q": order[2],
            "P": seasonal_order[0],
            "D": seasonal_order[1],
            "Q": seasonal_order[2],
            "m": seasonal_order[3],
            "AIC": aic,
            "BIC": float(fit.bic),
            "converged": bool(fit.mle_retvals.get("converged", True))
            if hasattr(fit, "mle_retvals")
            else True,
        }
    except Exception as exc:  # noqa: BLE001 - a failed fit must not stop the grid
        return {
            "p": order[0],
            "d": order[1],
            "q": order[2],
            "P": seasonal_order[0],
            "D": seasonal_order[1],
            "Q": seasonal_order[2],
            "m": seasonal_order[3],
            "AIC": np.nan,
            "BIC": np.nan,
            "converged": False,
            "error": str(exc)[:120],
        }


def grid_search_orders(
    y: pd.Series,
    p_range=config.P_RANGE,
    d_range=config.D_RANGE,
    q_range=config.Q_RANGE,
    seasonal_order: tuple[int, int, int, int] = config.STAGE1_SEASONAL_ORDER,
    n_jobs: int = -1,
    cache_path=None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Exhaustive (p, d, q) search by AIC, as required by the brief.

    The seasonal part is fixed at ``(0, 1, 0, 24)`` during this stage: the
    seasonal difference removes the daily cycle so the non-seasonal orders are
    chosen on the de-seasonalised dynamics, and each fit stays cheap enough for
    all 147 combinations to be estimated.
    """

    if cache_path is not None and cache_path.exists():
        if verbose:
            print(f"Loading cached SARIMA grid from {cache_path}")
        return pd.read_csv(cache_path)

    combos = list(itertools.product(p_range, d_range, q_range))
    if verbose:
        print(f"Fitting {len(combos)} (p, d, q) combinations with seasonal_order={seasonal_order}")

    try:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=n_jobs, verbose=5 if verbose else 0)(
            delayed(_fit_once)(y, combo, seasonal_order) for combo in combos
        )
    except ImportError:
        results = [_fit_once(y, combo, seasonal_order) for combo in combos]

    table = (
        pd.DataFrame(results)
        .sort_values("AIC", na_position="last")
        .reset_index(drop=True)
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(cache_path, index=False)

    return table


def grid_search_seasonal(
    y: pd.Series,
    order: tuple[int, int, int],
    seasonal_p=config.SEASONAL_P_RANGE,
    seasonal_d=config.SEASONAL_D_RANGE,
    seasonal_q=config.SEASONAL_Q_RANGE,
    m: int = config.DAILY_PERIOD,
    n_jobs: int = -1,
    cache_path=None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Second stage: search (P, D, Q) with the non-seasonal order fixed."""

    if cache_path is not None and cache_path.exists():
        if verbose:
            print(f"Loading cached seasonal grid from {cache_path}")
        return pd.read_csv(cache_path)

    combos = [
        (P, D, Q, m) for P, D, Q in itertools.product(seasonal_p, seasonal_d, seasonal_q)
    ]
    if verbose:
        print(f"Fitting {len(combos)} seasonal orders for order={order}")

    try:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=n_jobs, verbose=5 if verbose else 0)(
            delayed(_fit_once)(y, order, combo) for combo in combos
        )
    except ImportError:
        results = [_fit_once(y, order, combo) for combo in combos]

    table = (
        pd.DataFrame(results)
        .sort_values("AIC", na_position="last")
        .reset_index(drop=True)
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(cache_path, index=False)

    return table


def best_order(
    table: pd.DataFrame, require_convergence: bool = True
) -> tuple[tuple[int, int, int], tuple[int, int, int, int]]:
    """Pull the lowest-AIC specification out of a grid-search table.

    Fits whose optimiser did not converge are excluded by default.  Their
    likelihood - and therefore their AIC - is evaluated at a point the
    optimiser was still moving away from, so ranking them against converged
    fits is not meaningful.  In this dataset the overall AIC minimum is such a
    fit, and ignoring the flag would select a model on an unreliable number.
    """

    candidates = table.dropna(subset=["AIC"])

    if require_convergence and "converged" in candidates.columns:
        converged = candidates[candidates["converged"].astype(bool)]
        if not converged.empty:
            candidates = converged

    row = candidates.sort_values("AIC").iloc[0]

    order = (int(row["p"]), int(row["d"]), int(row["q"]))
    seasonal = (int(row["P"]), int(row["D"]), int(row["Q"]), int(row["m"]))

    return order, seasonal


# ------------------------------------------------------------------
# Fitting and forecasting
# ------------------------------------------------------------------


def fit_sarimax(
    y: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    exog: pd.DataFrame | None = None,
    start_params=None,
    maxiter: int = 200,
):
    """Fit the final specification on the training sample.

    ``start_params`` lets the SARIMAX-with-regressors fit begin from the
    converged target-only solution.  A seasonal state space with m = 24 is
    expensive to optimise, and warm-starting cuts the number of iterations
    substantially without changing the objective being maximised.
    """

    model = SARIMAX(
        y,
        exog=exog,
        order=order,
        seasonal_order=seasonal_order,
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    fit = model.fit(disp=False, maxiter=maxiter, start_params=start_params)

    if exog is None or start_params is None:
        return fit

    # A warm start can leave the optimiser sitting exactly where it began.
    # Because the regressors start at zero, that failure is silent: every
    # coefficient comes back as 0.0 with a p value of 1.0, which reads as
    # "these variables do nothing" rather than "these variables were never
    # estimated".  Detect it and refit from the default starting point,
    # keeping whichever fit the likelihood actually prefers.
    names = list(exog.columns)
    settled = fit.params.reindex(names).abs().max()

    if settled is not None and settled < 1e-4:
        print("  warm start left every regressor at zero; refitting from scratch")
        cold = model.fit(disp=False, maxiter=maxiter)
        if cold.aic < fit.aic:
            return cold

    return fit


def warm_start_params(fit, n_exog: int) -> np.ndarray:
    """Extend a target-only parameter vector with zeros for the regressors.

    ``SARIMAX`` orders its parameters with the exogenous coefficients first,
    so the zeros go at the front.
    """

    return np.concatenate([np.zeros(n_exog), np.asarray(fit.params, dtype=float)])


def fit_or_load(
    y: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    exog: pd.DataFrame | None = None,
    cache_path=None,
    **kwargs,
):
    """Fit a specification, reusing a cached fit when one matches.

    Estimating SARIMA(4,0,6)(1,1,1,24) takes minutes, and nothing about it
    changes when only the plotting or feature code has been edited.  The cache
    key includes the orders and the sample size, so a stale fit is never
    silently reused.
    """

    if cache_path is not None and cache_path.exists():
        try:
            import pickle

            with open(cache_path, "rb") as handle:
                cached = pickle.load(handle)

            key = (order, seasonal_order, len(y), None if exog is None else list(exog.columns))
            if cached.get("key") == key:
                print(f"Loaded cached SARIMA fit from {cache_path.name}")
                return cached["fit"]

            print(f"Cached fit in {cache_path.name} does not match; refitting")
        except Exception as exc:  # noqa: BLE001
            print(f"Could not read {cache_path.name} ({exc}); refitting")

    fit = fit_sarimax(y, order, seasonal_order, exog=exog, **kwargs)

    if cache_path is not None:
        try:
            import pickle

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            key = (order, seasonal_order, len(y), None if exog is None else list(exog.columns))
            with open(cache_path, "wb") as handle:
                pickle.dump({"key": key, "fit": fit}, handle)
            print(f"Cached SARIMA fit to {cache_path.name}")
        except Exception as exc:  # noqa: BLE001
            print(f"Could not cache the fit ({exc})")

    return fit


def forecast_with_intervals(
    fit,
    index: pd.DatetimeIndex,
    exog: pd.DataFrame | None = None,
    level: float = 0.95,
) -> pd.DataFrame:
    """24-hour-ahead point forecast plus a prediction interval."""

    result = fit.get_forecast(steps=len(index), exog=exog)

    mean = result.predicted_mean
    conf = result.conf_int(alpha=1 - level)

    out = pd.DataFrame(
        {
            "mean": np.asarray(mean, dtype=float),
            "lower": np.asarray(conf.iloc[:, 0], dtype=float),
            "upper": np.asarray(conf.iloc[:, 1], dtype=float),
        },
        index=index,
    )

    return out


def rolling_origin_forecast(
    fit,
    y: pd.Series,
    blocks: list[pd.DatetimeIndex],
    exog: pd.DataFrame | None = None,
    level: float = 0.95,
    name: str = "sarima",
) -> tuple[pd.Series, pd.DataFrame]:
    """Forecast each 24-hour block, extending the state with observed data.

    ``append(..., refit=False)`` feeds the newly observed day into the state
    space filter without re-estimating the parameters.  That mirrors how a
    deployed model behaves between retraining cycles, and it keeps the
    evaluation strictly out of sample: the parameters only ever saw the
    training period.
    """

    current = fit
    means, intervals = [], []

    for block in blocks:
        block_exog = exog.loc[block] if exog is not None else None
        forecast = forecast_with_intervals(current, block, exog=block_exog, level=level)

        means.append(forecast["mean"])
        intervals.append(forecast)

        observed = y.loc[block]
        observed_exog = exog.loc[block] if exog is not None else None
        current = current.append(observed, exog=observed_exog, refit=False)

    series = pd.concat(means)
    series.name = name

    return series, pd.concat(intervals)


def residual_frame(fit, y: pd.Series) -> pd.Series:
    """In-sample residuals aligned to the training index."""

    resid = pd.Series(np.asarray(fit.resid, dtype=float), index=y.index)

    # The first season of residuals is dominated by state-space initialisation.
    return resid.iloc[config.DAILY_PERIOD :]


def summarise_fit(fit, order, seasonal_order) -> dict:
    return {
        "order": str(order),
        "seasonal_order": str(seasonal_order),
        "AIC": float(fit.aic),
        "BIC": float(fit.bic),
        "log_likelihood": float(fit.llf),
        "n_parameters": int(len(fit.params)),
    }
