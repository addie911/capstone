"""Model explainability: permutation importance and partial dependence."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_importance_table(
    pipeline: Any,
    X: pd.DataFrame,
    y: Any,
    *,
    features: list[str] | None = None,
    repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    features = features or list(X.columns)
    result = permutation_importance(
        pipeline, X[features], np.asarray(y).astype(int),
        scoring="average_precision", n_repeats=repeats, random_state=seed, n_jobs=1,
    )
    return (
        pd.DataFrame(
            {
                "feature": features,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def partial_dependence_table(
    pipeline: Any,
    X: pd.DataFrame,
    features: list[str],
    *,
    grid_resolution: int = 20,
) -> pd.DataFrame:
    """Average predicted risk as one numeric feature sweeps its own quantiles."""
    rows: list[dict[str, Any]] = []
    for feature in features:
        if feature not in X.columns:
            continue
        values = pd.to_numeric(X[feature], errors="coerce").dropna()
        if values.empty:
            continue
        grid = np.unique(np.quantile(values, np.linspace(0.02, 0.98, grid_resolution)))
        for value in grid:
            sample = X.copy()
            sample[feature] = value
            probability = pipeline.predict_proba(sample)[:, 1].mean()
            rows.append({"feature": feature, "value": round(float(value), 4), "mean_risk": round(float(probability), 5)})
    return pd.DataFrame(rows)


def logistic_coefficients(pipeline: Any, feature_names: list[str]) -> pd.DataFrame:
    """Odds-ratio view for linear models (empty for tree ensembles)."""
    model = pipeline.named_steps["model"] if hasattr(pipeline, "named_steps") else pipeline
    estimator = getattr(model, "estimator_", model)
    coefficients = getattr(estimator, "coef_", None)
    if coefficients is None:
        return pd.DataFrame(columns=["feature", "coefficient", "odds_ratio"])
    values = np.ravel(coefficients)
    if len(values) != len(feature_names):
        return pd.DataFrame(columns=["feature", "coefficient", "odds_ratio"])
    frame = pd.DataFrame({"feature": feature_names, "coefficient": values})
    frame["odds_ratio"] = np.exp(frame["coefficient"]).round(4)
    return frame.reindex(frame["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def student_risk_drivers(
    pipeline: Any,
    row: pd.DataFrame,
    features: list[str],
    *,
    top: int = 6,
) -> list[dict[str, Any]]:
    """Cheap local explanation: how much the mean risk moves if each value is
    replaced by the training median/mode. Used for the advisor drill-down.
    """
    base = float(pipeline.predict_proba(row[features])[:, 1][0])
    drivers: list[dict[str, Any]] = []
    for feature in features:
        perturbed = row.copy()
        series = pd.to_numeric(perturbed[feature], errors="coerce")
        if series.notna().any():
            perturbed[feature] = float(series.median())
        else:
            perturbed[feature] = perturbed[feature].iloc[0]
        shifted = float(pipeline.predict_proba(perturbed[features])[:, 1][0])
        drivers.append({"feature": feature, "delta": round(base - shifted, 5)})
    drivers.sort(key=lambda item: abs(item["delta"]), reverse=True)
    return drivers[:top]
