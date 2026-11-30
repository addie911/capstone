"""Outlier detection used for reporting, guardrails and feature handling.

Two classical methods (IQR and Z-score) plus an optional multivariate
IsolationForest pass. Outliers are *flagged and reported*, not blindly deleted:
a student who never attends is an outlier and also the most important case for
the advising team.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd


@dataclass
class OutlierSummary:
    column: str
    method: str
    lower: float
    upper: float
    count: int
    rate: float
    minimum: float
    maximum: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "method": self.method,
            "lower": None if pd.isna(self.lower) else round(float(self.lower), 4),
            "upper": None if pd.isna(self.upper) else round(float(self.upper), 4),
            "count": int(self.count),
            "rate": round(float(self.rate), 5),
            "min": None if pd.isna(self.minimum) else round(float(self.minimum), 4),
            "max": None if pd.isna(self.maximum) else round(float(self.maximum), 4),
        }


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    values = numeric(series).dropna()
    if values.empty:
        return (np.nan, np.nan)
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    spread = q3 - q1
    return (float(q1 - k * spread), float(q3 + k * spread))


def zscore_bounds(series: pd.Series, threshold: float = 3.0) -> tuple[float, float]:
    values = numeric(series).dropna()
    if values.empty or values.std(ddof=0) == 0:
        return (np.nan, np.nan)
    mean, std = values.mean(), values.std(ddof=0)
    return (float(mean - threshold * std), float(mean + threshold * std))


def flag_outliers(series: pd.Series, method: str = "iqr", k: float = 1.5, threshold: float = 3.0) -> pd.Series:
    values = numeric(series)
    if method == "iqr":
        lower, upper = iqr_bounds(values, k=k)
    elif method == "zscore":
        lower, upper = zscore_bounds(values, threshold=threshold)
    else:
        raise ValueError("method must be 'iqr' or 'zscore'")
    if pd.isna(lower) or pd.isna(upper):
        return pd.Series(False, index=values.index)
    return (values < lower) | (values > upper)


def summarise(series: pd.Series, column: str, method: str, k: float = 1.5, threshold: float = 3.0) -> OutlierSummary:
    values = numeric(series)
    if method == "iqr":
        lower, upper = iqr_bounds(values, k=k)
    else:
        lower, upper = zscore_bounds(values, threshold=threshold)
    mask = flag_outliers(values, method=method, k=k, threshold=threshold)
    return OutlierSummary(
        column=column,
        method=method,
        lower=lower,
        upper=upper,
        count=int(mask.sum()),
        rate=float(mask.mean()) if len(mask) else 0.0,
        minimum=float(values.min()) if values.notna().any() else np.nan,
        maximum=float(values.max()) if values.notna().any() else np.nan,
    )


def scan(
    frame: pd.DataFrame,
    columns: Iterable[str],
    *,
    methods: tuple[str, ...] = ("iqr", "zscore"),
    k: float = 1.5,
    threshold: float = 3.0,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in columns:
        if column not in frame.columns:
            continue
        for method in methods:
            rows.append(summarise(frame[column], column, method, k=k, threshold=threshold).to_dict())
    return pd.DataFrame(rows)


def winsorize(series: pd.Series, lower: float, upper: float) -> pd.Series:
    values = numeric(series)
    return values.clip(lower=lower, upper=upper)


def isolation_forest_flags(
    frame: pd.DataFrame, columns: Iterable[str], *, contamination: float = 0.02, seed: int = 42
) -> pd.Series:
    """Multivariate outlier flag. Returns all-False if scikit-learn is unavailable."""
    columns = [column for column in columns if column in frame.columns]
    if not columns:
        return pd.Series(False, index=frame.index)
    matrix = frame[columns].apply(pd.to_numeric, errors="coerce")
    matrix = matrix.fillna(matrix.median(numeric_only=True)).fillna(0.0)
    try:
        from sklearn.ensemble import IsolationForest

        model = IsolationForest(contamination=contamination, random_state=seed, n_jobs=1)
        labels = model.fit_predict(matrix.to_numpy())
        return pd.Series(labels == -1, index=frame.index)
    except Exception:  # pragma: no cover - defensive fallback
        return pd.Series(False, index=frame.index)
