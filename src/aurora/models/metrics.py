"""Classification metrics, threshold selection and intervention economics.

All metrics are computed from raw probabilities so the dashboard, report and
tests share one definition. The business layer converts a confusion matrix into
advisors' workload, intervention cost and retained tuition, which is what the
Office of Student Success actually cares about.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _arrays(y_true: Any, y_prob: Any) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    return y, p


def confusion(y_true: Any, y_prob: Any, threshold: float) -> dict[str, int]:
    y, p = _arrays(y_true, y_prob)
    predicted = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def probability_metrics(y_true: Any, y_prob: Any) -> dict[str, float]:
    y, p = _arrays(y_true, y_prob)
    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan"), "brier": float("nan"),
                "log_loss": float("nan"), "ks": float("nan"), "gini": float("nan")}
    fpr, tpr, _ = roc_curve(y, p)
    ks = float(np.max(tpr - fpr))
    roc = float(roc_auc_score(y, p))
    return {
        "roc_auc": round(roc, 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
        "ks": round(ks, 4),
        "gini": round(2 * roc - 1, 4),
        "base_rate": round(float(y.mean()), 4),
        "n": int(len(y)),
        "positives": int(y.sum()),
    }


def threshold_metrics(y_true: Any, y_prob: Any, threshold: float) -> dict[str, float]:
    y, p = _arrays(y_true, y_prob)
    predicted = (p >= threshold).astype(int)
    counts = confusion(y, p, threshold)
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    beta = 2.0
    f2 = (1 + beta**2) * precision * recall / (beta**2 * precision + recall) if (precision + recall) else 0.0
    alert_rate = float(predicted.mean())
    lift = precision / float(y.mean()) if y.mean() else 0.0
    return {
        "threshold": round(float(threshold), 4),
        **counts,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
        "accuracy": round(float(accuracy_score(y, predicted)), 4),
        "alert_rate": round(alert_rate, 4),
        "lift": round(float(lift), 4),
    }


def threshold_table(
    y_true: Any, y_prob: Any, grid: list[float] | None = None
) -> pd.DataFrame:
    grid = grid or [round(value, 3) for value in np.arange(0.05, 0.96, 0.05)]
    y, p = _arrays(y_true, y_prob)
    rows = [threshold_metrics(y, p, threshold) for threshold in grid]
    return pd.DataFrame(rows)


def select_threshold(
    y_true: Any,
    y_prob: Any,
    *,
    grid: list[float] | None = None,
    metric: str = "f2",
    min_precision: float | None = None,
) -> tuple[float, pd.DataFrame]:
    """Pick the threshold maximising ``metric`` on validation predictions."""
    table = threshold_table(y_true, y_prob, grid)
    candidates = table
    if min_precision is not None:
        filtered = candidates[candidates["precision"] >= min_precision]
        if not filtered.empty:
            candidates = filtered
    best = candidates.sort_values([metric, "precision"], ascending=False).iloc[0]
    return float(best["threshold"]), table


def capacity_metrics(y_true: Any, y_prob: Any, capacity: int) -> dict[str, float]:
    """Evaluate a fixed-capacity policy: flag the top-N students by risk."""
    y, p = _arrays(y_true, y_prob)
    capacity = int(min(max(capacity, 0), len(y)))
    order = np.argsort(-p)
    flagged = np.zeros(len(y), dtype=int)
    flagged[order[:capacity]] = 1
    tp = int(((flagged == 1) & (y == 1)).sum())
    fp = int(((flagged == 1) & (y == 0)).sum())
    fn = int(((flagged == 0) & (y == 1)).sum())
    tn = int(((flagged == 0) & (y == 0)).sum())
    precision = tp / capacity if capacity else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    cutoff = float(p[order[capacity - 1]]) if capacity else 1.0
    return {
        "capacity": capacity,
        "cutoff_probability": round(cutoff, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision_at_capacity": round(precision, 4),
        "recall_at_capacity": round(recall, 4),
        "alert_rate": round(capacity / len(y), 4) if len(y) else 0.0,
        "lift_at_capacity": round(precision / float(y.mean()), 4) if y.mean() else 0.0,
    }


def intervention_value(
    y_true: Any,
    y_prob: Any,
    *,
    threshold: float | None = None,
    capacity: int | None = None,
    intervention_cost: float = 250.0,
    tuition_per_term: float = 4200.0,
    retention_uplift: float = 0.30,
) -> dict[str, float]:
    """Translate a flagging policy into cost, retained tuition and net value.

    ``retention_uplift`` is the assumed share of correctly flagged students who
    are retained because of the intervention. It is an explicit assumption, not
    a causal estimate, and is shown as such in the report.
    """
    y, p = _arrays(y_true, y_prob)
    if capacity is not None:
        stats = capacity_metrics(y, p, capacity)
        flagged = stats["capacity"]
        tp = stats["tp"]
        fp = stats["fp"]
    else:
        threshold = 0.5 if threshold is None else float(threshold)
        counts = confusion(y, p, threshold)
        flagged = counts["tp"] + counts["fp"]
        tp, fp = counts["tp"], counts["fp"]
    cost = flagged * intervention_cost
    retained = tp * tuition_per_term * retention_uplift
    net = retained - cost
    return {
        "flagged": int(flagged),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "intervention_cost": round(float(cost), 2),
        "retained_tuition": round(float(retained), 2),
        "net_value": round(float(net), 2),
        "roi": round(float(net / cost), 4) if cost else 0.0,
        "assumed_uplift": retention_uplift,
        "assumption": "30% of correctly flagged students retained",
    }


def decile_lift(y_true: Any, y_prob: Any) -> pd.DataFrame:
    y, p = _arrays(y_true, y_prob)
    frame = pd.DataFrame({"y": y, "p": p})
    frame["decile"] = pd.qcut(frame["p"].rank(method="first", ascending=False), 10, labels=False) + 1
    grouped = frame.groupby("decile", as_index=False).agg(
        n=("y", "size"), positives=("y", "sum"), mean_score=("p", "mean")
    )
    grouped["precision"] = (grouped["positives"] / grouped["n"]).round(4)
    grouped["recall"] = (grouped["positives"] / frame["y"].sum()).round(4) if frame["y"].sum() else 0.0
    grouped["cumulative_recall"] = grouped["recall"].cumsum().round(4)
    grouped["lift"] = (grouped["precision"] / frame["y"].mean()).round(4) if frame["y"].mean() else 0.0
    return grouped


def calibration_table(y_true: Any, y_prob: Any, bins: int = 10) -> pd.DataFrame:
    y, p = _arrays(y_true, y_prob)
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.cut(frame["p"], bins=np.linspace(0, 1, bins + 1), include_lowest=True)
    grouped = frame.groupby("bin", observed=True, as_index=False).agg(
        n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")
    )
    grouped["bin"] = grouped["bin"].astype(str)
    grouped["gap"] = (grouped["observed"] - grouped["predicted"]).round(4)
    return grouped


def expected_calibration_error(y_true: Any, y_prob: Any, bins: int = 10) -> float:
    table = calibration_table(y_true, y_prob, bins)
    weights = table["n"] / table["n"].sum()
    return round(float((weights * table["gap"].abs()).sum()), 4)


def summarize(y_true: Any, y_prob: Any, threshold: float, config: dict[str, Any]) -> dict[str, Any]:
    """One payload combining probability, threshold and business metrics."""
    model_config = config["model"]
    payload: dict[str, Any] = {
        "probability": probability_metrics(y_true, y_prob),
        "at_threshold": threshold_metrics(y_true, y_prob, threshold),
        "at_capacity": capacity_metrics(y_true, y_prob, int(model_config["capacity_per_term"])),
        "value_at_capacity": intervention_value(
            y_true,
            y_prob,
            capacity=int(model_config["capacity_per_term"]),
            intervention_cost=float(model_config["intervention_cost"]),
            tuition_per_term=float(model_config["tuition_per_term"]),
        ),
        "calibration_error": expected_calibration_error(y_true, y_prob),
    }
    return payload
