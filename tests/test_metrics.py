"""Metric definitions, threshold selection and intervention economics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aurora.models.metrics import (
    capacity_metrics,
    confusion,
    decile_lift,
    expected_calibration_error,
    intervention_value,
    probability_metrics,
    select_threshold,
    threshold_metrics,
    threshold_table,
)


@pytest.fixture
def simple() -> tuple[np.ndarray, np.ndarray]:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.10, 0.40, 0.35, 0.80])
    return y, p


def test_confusion_counts(simple):
    y, p = simple
    counts = confusion(y, p, 0.30)
    assert counts == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}


def test_threshold_metrics_hand_computed(simple):
    y, p = simple
    metrics = threshold_metrics(y, p, 0.30)
    assert metrics["tp"] == 2 and metrics["fp"] == 1
    assert metrics["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["specificity"] == pytest.approx(0.5)
    assert metrics["alert_rate"] == pytest.approx(0.75)
    assert metrics["lift"] == pytest.approx(4 / 3, abs=1e-3)


def test_probability_metrics_perfect_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
    metrics = probability_metrics(y, p)
    assert metrics["roc_auc"] == 1.0
    assert metrics["ks"] == 1.0
    assert metrics["gini"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["n"] == 6 and metrics["positives"] == 3


def test_probability_metrics_degenerate_labels():
    metrics = probability_metrics([0, 0, 0], [0.1, 0.2, 0.3])
    assert np.isnan(metrics["roc_auc"])


def test_threshold_table_is_monotonic_in_alert_rate(simple):
    y, p = simple
    table = threshold_table(y, p, [0.1, 0.3, 0.5, 0.9])
    assert isinstance(table, pd.DataFrame)
    assert table["alert_rate"].is_monotonic_decreasing


def test_select_threshold_prefers_recall_weighted_metric():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(0.35 * y + rng.normal(0, 0.25, 500), 0.001, 0.999)
    threshold, table = select_threshold(y, p, metric="f2")
    assert 0.05 <= threshold <= 0.95
    assert table["f2"].max() == pytest.approx(table.loc[table["threshold"] == threshold, "f2"].iloc[0])


def test_capacity_metrics_flag_top_n(simple):
    y, p = simple
    stats = capacity_metrics(y, p, 2)
    assert stats["capacity"] == 2
    assert stats["tp"] == 1
    assert stats["fp"] == 1
    assert stats["precision_at_capacity"] == 0.5
    assert stats["cutoff_probability"] == 0.4


def test_intervention_value_arithmetic(simple):
    y, p = simple
    value = intervention_value(
        y, p, capacity=2, intervention_cost=250, tuition_per_term=4200, retention_uplift=0.30
    )
    assert value["flagged"] == 2
    assert value["intervention_cost"] == 500
    assert value["retained_tuition"] == pytest.approx(1260, abs=1)
    assert value["net_value"] == pytest.approx(760, abs=1)


def test_decile_lift_shape_and_recall():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    p = np.clip(0.4 * y + rng.normal(0, 0.3, 400), 0, 1)
    lift = decile_lift(y, p)
    assert len(lift) == 10
    assert lift["recall"].sum() == pytest.approx(1.0, abs=5e-3)
    assert lift["cumulative_recall"].iloc[-1] == pytest.approx(1.0, abs=5e-3)


def test_calibration_error_is_small_for_calibrated_scores():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 4000)
    y = rng.binomial(1, p)
    assert expected_calibration_error(y, p) < 0.05
