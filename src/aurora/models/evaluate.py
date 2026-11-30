"""Held-out evaluation, cohort slices and fairness monitoring."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aurora.models.metrics import (
    calibration_table,
    capacity_metrics,
    decile_lift,
    intervention_value,
    probability_metrics,
    threshold_metrics,
)

SLICE_DIMENSIONS = [
    "gender",
    "first_generation",
    "is_international",
    "scholarship",
    "entry_mode",
    "faculty",
]


def risk_tier(probability: float, threshold: float) -> str:
    if probability >= max(threshold, 0.55):
        return "High"
    if probability >= max(threshold * 0.65, 0.20):
        return "Medium"
    return "Low"


def add_scores(frame: pd.DataFrame, probabilities: np.ndarray, threshold: float) -> pd.DataFrame:
    scored = frame.copy()
    scored["risk_probability"] = np.round(probabilities, 6)
    scored["flagged"] = scored["risk_probability"] >= threshold
    scored["risk_tier"] = scored["risk_probability"].map(lambda value: risk_tier(float(value), threshold))
    return scored


def slice_performance(
    scored: pd.DataFrame,
    dimensions: list[str] | None = None,
    *,
    min_size: int = 25,
) -> pd.DataFrame:
    """Precision/recall by cohort slice with the flag rate for context."""
    dimensions = dimensions or SLICE_DIMENSIONS
    rows: list[dict[str, Any]] = []
    for dimension in dimensions:
        if dimension not in scored.columns:
            continue
        for value, group in scored.groupby(dimension, dropna=False):
            if len(group) < min_size:
                continue
            tp = int(((group["flagged"]) & (group["at_risk"] == 1)).sum())
            fp = int(((group["flagged"]) & (group["at_risk"] == 0)).sum())
            fn = int(((~group["flagged"]) & (group["at_risk"] == 1)).sum())
            positives = int(group["at_risk"].sum())
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            rows.append(
                {
                    "slice": f"{dimension}={value}",
                    "dimension": dimension,
                    "value": str(value),
                    "n": int(len(group)),
                    "positives": positives,
                    "base_rate": round(positives / len(group), 4),
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "flag_rate": round(float(group["flagged"].mean()), 4),
                    "mean_risk": round(float(group["risk_probability"].mean()), 4),
                }
            )
    return pd.DataFrame(rows).sort_values(["dimension", "n"], ascending=[True, False]).reset_index(drop=True)


def fairness_gaps(slices: pd.DataFrame) -> dict[str, Any]:
    """Largest recall/precision gap across values of each protected dimension."""
    gaps: dict[str, Any] = {}
    for dimension, group in slices.groupby("dimension"):
        if len(group) < 2:
            continue
        gaps[dimension] = {
            "recall_gap": round(float(group["recall"].max() - group["recall"].min()), 4),
            "precision_gap": round(float(group["precision"].max() - group["precision"].min()), 4),
            "flag_rate_gap": round(float(group["flag_rate"].max() - group["flag_rate"].min()), 4),
            "worst_recall_slice": str(group.loc[group["recall"].idxmin(), "slice"]),
        }
    return gaps


def evaluate_predictions(
    scored: pd.DataFrame,
    *,
    threshold: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Full evaluation payload for the report, dashboard and MLflow."""
    y = scored["at_risk"].astype(int).to_numpy()
    p = scored["risk_probability"].to_numpy()
    model_config = config["model"]

    payload: dict[str, Any] = {
        "test_term": str(config["model"]["test_term"]),
        "rows": int(len(scored)),
        "positives": int(y.sum()),
        "base_rate": round(float(y.mean()), 4),
        "threshold": round(float(threshold), 4),
        "probability": probability_metrics(y, p),
        "at_threshold": threshold_metrics(y, p, threshold),
        "at_capacity": capacity_metrics(y, p, int(model_config["capacity_per_term"])),
        "value_at_capacity": intervention_value(
            y,
            p,
            capacity=int(model_config["capacity_per_term"]),
            intervention_cost=float(model_config["intervention_cost"]),
            tuition_per_term=float(model_config["tuition_per_term"]),
        ),
    }
    slices = slice_performance(scored)
    payload["slices"] = slices.to_dict(orient="records")
    payload["fairness_gaps"] = fairness_gaps(slices)
    payload["deciles"] = decile_lift(y, p).to_dict(orient="records")
    payload["calibration"] = calibration_table(y, p).to_dict(orient="records")
    return payload
