"""Training, evaluation, persistence and explainability."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aurora.models.registry import ModelRegistry


@pytest.fixture(scope="module")
def result(trained):
    return trained


def test_training_returns_complete_result(result):
    assert result.model_version
    assert result.algorithm
    assert 0.05 <= result.threshold <= 0.95
    assert len(result.leaderboard) >= 5
    assert not result.importance.empty
    assert "probability" in result.metrics
    assert "at_capacity" in result.metrics


def test_leaderboard_covers_model_zoo(result):
    names = set(result.leaderboard["model"])
    assert {"logistic_regression", "random_forest", "hist_gradient_boosting"} <= names
    assert result.leaderboard["pr_auc"].between(0.5, 1.0).all()


def test_model_beats_base_rate(result):
    probability = result.metrics["probability"]
    assert probability["pr_auc"] > probability["base_rate"] + 0.10
    assert probability["roc_auc"] > 0.75


def test_test_predictions_are_valid(result, features, config):
    predictions = result.predictions
    assert len(predictions) == len(features.frame[features.frame["term_name"] == config["model"]["test_term"]])
    assert predictions["risk_probability"].between(0, 1).all()
    assert set(predictions["risk_tier"]) <= {"High", "Medium", "Low"}
    assert predictions["flagged"].dtype == bool


def test_capacity_policy_is_consistent(result, config):
    capacity = result.metrics["at_capacity"]
    assert capacity["capacity"] == config["model"]["capacity_per_term"]
    assert capacity["tp"] + capacity["fp"] == capacity["capacity"]
    assert 0 <= capacity["precision_at_capacity"] <= 1
    assert capacity["recall_at_capacity"] >= capacity["precision_at_capacity"] - 0.5


def test_fairness_slices_present(result):
    slices = pd.DataFrame(result.metrics["slices"])
    assert not slices.empty
    assert {"slice", "precision", "recall", "flag_rate", "n"} <= set(slices.columns)
    assert slices["n"].gt(0).all()
    gaps = result.metrics["fairness_gaps"]
    assert gaps
    for stats in gaps.values():
        assert 0 <= stats["recall_gap"] <= 1


def test_threshold_metrics_internally_consistent(result):
    at_threshold = result.metrics["at_threshold"]
    tp, fp, fn = at_threshold["tp"], at_threshold["fp"], at_threshold["fn"]
    assert math.isclose(at_threshold["precision"], tp / (tp + fp), rel_tol=1e-3)
    assert math.isclose(at_threshold["recall"], tp / (tp + fn), rel_tol=1e-3)


def test_registry_roundtrip(result, sandbox, features):
    registry = ModelRegistry(Path(sandbox["paths"]["models"]))
    assert result.model_version in registry.versions()
    bundle = registry.load(result.model_version)
    assert bundle.feature_columns == features.feature_columns
    assert bundle.threshold == pytest.approx(result.threshold)

    sample = features.frame[features.feature_columns].head(25)
    first = result.pipeline.predict_proba(sample)[:, 1]
    second = bundle.pipeline.predict_proba(sample)[:, 1]
    np.testing.assert_allclose(first, second, atol=1e-6)


def test_manifest_records_governance_metadata(result, sandbox):
    manifest = json.loads((Path(sandbox["paths"]["models"]) / "latest.json").read_text(encoding="utf-8"))
    assert manifest["model_version"] == result.model_version
    full = json.loads((Path(sandbox["paths"]["models"]) / "model_manifest.json").read_text(encoding="utf-8"))
    assert full["seed"] == 42
    assert full["data_version"]
    assert full["notes"]
    assert full["n_features"] == len(full["feature_columns"])


def test_importance_and_dependence_tables(result, sandbox):
    assert result.importance["importance_mean"].notna().all()
    dependence = pd.read_csv(Path(sandbox["paths"]["reports"]) / "partial_dependence.csv")
    assert {"feature", "value", "mean_risk"} <= set(dependence.columns)
    assert dependence["mean_risk"].between(0, 1).all()


def test_metrics_json_is_serialisable(result, sandbox):
    payload = json.loads((Path(sandbox["paths"]["reports"]) / "metrics.json").read_text(encoding="utf-8"))
    assert payload["test_term"] == result.metrics["test_term"]
    assert payload["threshold"] == pytest.approx(result.threshold, abs=1e-4)
    assert "leaderboard" in payload
    json.dumps(payload)


def test_run_summary_appended(result, sandbox):
    summary = pd.read_csv(Path(sandbox["paths"]["reports"]) / "runs_summary.csv")
    assert len(summary) >= 1
    assert summary["pr_auc"].notna().all()
