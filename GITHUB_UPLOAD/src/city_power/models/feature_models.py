"""Feature-based machine-learning models (Parts 5 and 6 of the assignment).

The model is a *direct* 24-hour forecaster: because every feature is built from
information available at least 24 hours before the timestamp it describes, one
fitted model can predict any lead time from 1 to 24 hours without ever feeding
its own predictions back in.  That avoids the error accumulation of a recursive
scheme and keeps the leakage argument simple to verify.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config, features

try:  # XGBoost is the model named in the brief; the fallback keeps the
    from xgboost import XGBRegressor  # pipeline runnable without it.

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    HAS_XGBOOST = False

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV


def make_model(kind: str = "xgboost", random_state: int = config.RANDOM_STATE):
    """Instantiate one of the feature-based regressors."""

    if kind == "xgboost":
        if not HAS_XGBOOST:
            raise ImportError("xgboost is not installed")
        return XGBRegressor(
            n_estimators=700,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=1.0,
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=-1,
        )

    if kind == "hgb":
        return HistGradientBoostingRegressor(
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        )

    if kind == "random_forest":
        return RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1,
        )

    if kind == "ridge":
        return RidgeCV(alphas=np.logspace(-3, 3, 13))

    raise ValueError(f"unknown model kind: {kind}")


def fit_feature_model(
    train_table: pd.DataFrame,
    feature_cols: list[str],
    target: str = config.TARGET,
    kind: str = "xgboost",
    log_target: bool = False,
):
    """Fit a regressor on the training rows only.

    Whether the target is fitted on the log scale is a per dataset decision.
    A city wide aggregate is close to symmetric: zone 1 has skewness 0.21, and
    ``log1p`` overcorrects it into a left skew of -0.16. Applying the transform
    would trade one distortion for a slightly larger one, so ``log_target``
    defaults to False and the model is fitted on the raw kilowatt readings.
    """

    model = make_model(kind)

    X = train_table[feature_cols]
    y = train_table[target]

    if log_target:
        model.fit(X, np.log1p(y))
    else:
        model.fit(X, y)

    return model


def predict_feature_model(
    model,
    table: pd.DataFrame,
    feature_cols: list[str],
    index: pd.DatetimeIndex,
    name: str = "feature_model",
    log_target: bool = False,
) -> pd.Series:
    """Predict the requested timestamps and undo the log transform."""

    X = table.loc[index, feature_cols]
    raw = model.predict(X)

    values = np.expm1(raw) if log_target else raw
    values = np.clip(values, 0, None)

    return pd.Series(values, index=index, name=name)


def fit_and_forecast(
    table: pd.DataFrame,
    test_index: pd.DatetimeIndex,
    mode: str = "operational",
    kind: str = "xgboost",
    target: str = config.TARGET,
    log_target: bool = False,
) -> tuple[pd.Series, object, list[str]]:
    """Train on everything before the test period and predict every test hour.

    Note that a single fit covers all 14 origins.  This is legitimate because
    the features of a row that is ``h <= 24`` hours after an origin only use
    observations from at or before that origin, so no test-period information
    reaches the model.
    """

    feature_cols = features.select_features(table, mode=mode, target=target)

    train_table = table.loc[table.index < test_index[0]]
    model = fit_feature_model(
        train_table, feature_cols, target=target, kind=kind, log_target=log_target
    )

    name = "feature_model" if mode == "operational" else "feature_model_conditional"
    preds = predict_feature_model(
        model, table, feature_cols, test_index, name=name, log_target=log_target
    )

    return preds, model, feature_cols


def importance_table(
    model,
    table: pd.DataFrame,
    feature_cols: list[str],
    target: str = config.TARGET,
    top_n: int = 25,
    permutation: bool = False,
    sample_index: pd.DatetimeIndex | None = None,
    log_target: bool = False,
) -> pd.DataFrame:
    """Feature importance, optionally by permutation on a held-out slice."""

    if permutation and sample_index is not None:
        X = table.loc[sample_index, feature_cols]
        y = table.loc[sample_index, target]
        y = np.log1p(y) if log_target else y

        result = permutation_importance(
            model, X, y, n_repeats=5, random_state=config.RANDOM_STATE, n_jobs=-1
        )
        values = result.importances_mean
    elif hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:  # linear model
        values = np.abs(getattr(model, "coef_", np.zeros(len(feature_cols))))

    out = (
        pd.DataFrame({"feature": feature_cols, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    out["group"] = out["feature"].map(_group_lookup(feature_cols))

    return out.head(top_n) if top_n else out


def _group_lookup(feature_cols: list[str]) -> dict[str, str]:
    groups = features.feature_groups(feature_cols)
    return {col: group for group, cols in groups.items() for col in cols}


def group_importance(importances: pd.DataFrame) -> pd.DataFrame:
    """Aggregate importance by feature family."""

    return (
        importances.groupby("group")["importance"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )


def run_ablation(
    table: pd.DataFrame,
    test_index: pd.DatetimeIndex,
    actual: pd.Series,
    y_train,
    kind: str = "xgboost",
    target: str = config.TARGET,
) -> pd.DataFrame:
    """Refit the model on nested feature sets to see which families matter."""

    from ..evaluation import evaluate_forecast

    rows = []
    for label, cols in features.ablation_sets(table, target=target).items():
        train_table = table.loc[table.index < test_index[0]]
        model = fit_feature_model(train_table, cols, target=target, kind=kind)
        preds = predict_feature_model(model, table, cols, test_index, name=label)

        metrics = evaluate_forecast(label, actual, preds, y_train)
        metrics["n_features"] = len(cols)
        rows.append(metrics)

    return pd.DataFrame(rows)


def quantile_intervals(
    table: pd.DataFrame,
    feature_cols: list[str],
    test_index: pd.DatetimeIndex,
    target: str = config.TARGET,
    quantiles: tuple[float, float] = (0.1, 0.9),
) -> pd.DataFrame:
    """Empirical prediction interval from two quantile-regression fits.

    These two fits use ``log1p`` whatever ``log_target`` is set to for the
    point forecast, which is deliberate rather than an oversight. Quantiles are
    equivariant under any increasing transform, so ``expm1`` of the qth
    quantile of ``log1p(Y)`` is the qth quantile of ``Y`` itself, and the
    interval is valid on the original scale either way. Fitting on the log
    scale simply keeps the quantile loss better conditioned when the target
    spans orders of magnitude.
    """

    train_table = table.loc[table.index < test_index[0]]
    X_train = train_table[feature_cols]
    y_train = np.log1p(train_table[target])

    out = {}
    for q, label in zip(quantiles, ["lower", "upper"]):
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=300,
            learning_rate=0.05,
            random_state=config.RANDOM_STATE,
        )
        model.fit(X_train, y_train)
        out[label] = np.clip(np.expm1(model.predict(table.loc[test_index, feature_cols])), 0, None)

    return pd.DataFrame(out, index=test_index)
