"""Train, select, calibrate, register and evaluate the risk model.

Protocol
--------
1. Train every candidate on the earliest terms (``train``).
2. Rank on the next term (``validation``) by PR-AUC.
3. Tune the decision threshold on validation predictions by F2 (recall-weighted).
4. Optionally calibrate if it improves Brier score without hurting ranking.
5. Refit the winner on train + validation.
6. Evaluate **once** on the future term (``test``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV

from aurora.config import as_flat_dict, ensure_directories, resolve_paths
from aurora.features import FeatureResult, candidate_pipelines, temporal_split
from aurora.features.contract import CENSUS_WEEK, TARGET_COLUMN
from aurora.io import utc_now_iso, write_dataframe, write_json
from aurora.models import plots
from aurora.models.evaluate import add_scores, evaluate_predictions
from aurora.models.explain import (
    partial_dependence_table,
    permutation_importance_table,
)
from aurora.models.metrics import probability_metrics, select_threshold, threshold_table
from aurora.models.registry import ModelRegistry
from aurora.models.tracking import ExperimentTracker


@dataclass
class TrainResult:
    model_version: str
    algorithm: str
    threshold: float
    pipeline: Any
    leaderboard: pd.DataFrame
    metrics: dict[str, Any]
    predictions: pd.DataFrame
    importance: pd.DataFrame
    paths: dict[str, str] = field(default_factory=dict)
    duration_seconds: float = 0.0
    calibration: str = "none"

    def summary(self) -> dict[str, Any]:
        probability = self.metrics.get("probability", {})
        at_threshold = self.metrics.get("at_threshold", {})
        at_capacity = self.metrics.get("at_capacity", {})
        return {
            "model_version": self.model_version,
            "algorithm": self.algorithm,
            "threshold": self.threshold,
            "calibration": self.calibration,
            "pr_auc": probability.get("pr_auc"),
            "roc_auc": probability.get("roc_auc"),
            "brier": probability.get("brier"),
            "precision": at_threshold.get("precision"),
            "recall": at_threshold.get("recall"),
            "f2": at_threshold.get("f2"),
            "precision_at_capacity": at_capacity.get("precision_at_capacity"),
            "recall_at_capacity": at_capacity.get("recall_at_capacity"),
            "duration_seconds": round(self.duration_seconds, 2),
        }


def _fit(estimator: Any, frame: pd.DataFrame, features: list[str], target: str) -> Any:
    fitted = clone(estimator)
    fitted.fit(frame[features], frame[target].astype(int))
    return fitted


def train(
    features: FeatureResult,
    config: dict[str, Any],
    *,
    track: bool = True,
    fast: bool = False,
    output_dir: str | Path | None = None,
) -> TrainResult:
    started = time.perf_counter()
    paths = ensure_directories(config)
    reports = Path(output_dir) if output_dir else paths["reports"]
    figures = paths["figures"]
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    frame = features.frame
    feature_columns = features.feature_columns
    categorical = features.categorical_columns
    numeric = features.numeric_columns
    split = temporal_split(frame, config)
    train_frame, validation_frame, test_frame = split["train"], split["validation"], split["test"]
    if train_frame.empty or validation_frame.empty or test_frame.empty:
        raise ValueError("Temporal split produced an empty fold; check the configured terms")

    seed = int(config["model"]["random_state"])
    grid = [float(value) for value in config["model"]["threshold_grid"]]
    candidates = candidate_pipelines(categorical, numeric, seed=seed, fast=fast)

    # -- 1. compare candidates on validation ------------------------------
    fitted: dict[str, Any] = {}
    validation_probabilities: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for name, pipeline in candidates.items():
        t0 = time.perf_counter()
        model = _fit(pipeline, train_frame, feature_columns, TARGET_COLUMN)
        probabilities = model.predict_proba(validation_frame[feature_columns])[:, 1]
        metrics = probability_metrics(validation_frame[TARGET_COLUMN], probabilities)
        rows.append(
            {
                "model": name,
                "family": "linear" if "logistic" in name else (
                    "forest" if "forest" in name else "boosting"
                ),
                "resampling": "smote" if "smote" in name else "class_weight",
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "brier": metrics["brier"],
                "log_loss": metrics["log_loss"],
                "fit_seconds": round(time.perf_counter() - t0, 2),
            }
        )
        fitted[name] = model
        validation_probabilities[name] = probabilities

    leaderboard = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    best_name = str(leaderboard.iloc[0]["model"])
    best_model = fitted[best_name]
    best_validation = validation_probabilities[best_name]

    # -- 2. optional calibration -----------------------------------------
    calibration = "none"
    try:
        calibrated = CalibratedClassifierCV(
            clone(candidates[best_name]),
            method="sigmoid",
            cv=3,
        )
        calibrated.fit(train_frame[feature_columns], train_frame[TARGET_COLUMN].astype(int))
        calibrated_validation = calibrated.predict_proba(validation_frame[feature_columns])[:, 1]
        raw_metrics = probability_metrics(validation_frame[TARGET_COLUMN], best_validation)
        calibrated_metrics = probability_metrics(validation_frame[TARGET_COLUMN], calibrated_validation)
        if (
            calibrated_metrics["brier"] < raw_metrics["brier"] - 0.004
            and calibrated_metrics["pr_auc"] >= raw_metrics["pr_auc"] - 0.01
        ):
            best_model = calibrated
            best_validation = calibrated_validation
            calibration = "sigmoid"
    except Exception:  # pragma: no cover - calibration is optional
        calibration = "none (unavailable)"

    # -- 3. threshold on validation --------------------------------------
    threshold, analysis = select_threshold(
        validation_frame[TARGET_COLUMN], best_validation, grid=grid, metric="f2"
    )

    # -- 4. refit on train + validation ----------------------------------
    development = pd.concat([train_frame, validation_frame], ignore_index=True)
    final_model = _fit(best_model, development, feature_columns, TARGET_COLUMN)

    # -- 5. evaluate once on the future term -----------------------------
    test_probabilities = final_model.predict_proba(test_frame[feature_columns])[:, 1]
    scored = add_scores(test_frame, test_probabilities, threshold)
    metrics = evaluate_predictions(scored, threshold=threshold, config=config)
    metrics["validation"] = {
        "rows": int(len(validation_frame)),
        "probability": probability_metrics(validation_frame[TARGET_COLUMN], best_validation),
    }
    metrics["leaderboard"] = leaderboard.to_dict(orient="records")
    metrics["training"] = {
        "train_rows": int(len(train_frame)),
        "validation_rows": int(len(validation_frame)),
        "development_rows": int(len(development)),
        "test_rows": int(len(test_frame)),
        "features": len(feature_columns),
        "candidates": len(candidates),
        "algorithm": best_name,
        "calibration": calibration,
        "threshold_metric": "f2",
        "census_week": CENSUS_WEEK,
    }

    # -- 6. explanations --------------------------------------------------
    importance = permutation_importance_table(
        final_model, test_frame[feature_columns], test_frame[TARGET_COLUMN], repeats=8, seed=seed
    )
    top_numeric = [column for column in importance["feature"].head(8) if column in numeric][:4]
    dependence = partial_dependence_table(final_model, test_frame[feature_columns], top_numeric)

    # -- 7. persist evidence ---------------------------------------------
    version = f"v{config['project']['version']}"
    registry = ModelRegistry(paths["models"])
    bundle = registry.save(
        final_model,
        model_version=version,
        algorithm=best_name,
        feature_columns=feature_columns,
        metrics={
            "test": metrics["probability"],
            "at_threshold": metrics["at_threshold"],
            "at_capacity": metrics["at_capacity"],
            "value_at_capacity": metrics["value_at_capacity"],
        },
        params={
            "calibration": calibration,
            "threshold_metric": "f2",
            "candidate_count": len(candidates),
            "census_week": CENSUS_WEEK,
            "leaderboard_top": leaderboard.head(3).to_dict(orient="records"),
        },
        threshold=threshold,
        data_version=str(config["api"]["snapshot_version"]),
        seed=seed,
        training_rows=int(len(development)),
        notes="Temporal holdout; features limited to census week.",
        extra={
            "categorical_columns": categorical,
            "numeric_columns": numeric,
            "test_term": str(config["model"]["test_term"]),
            "validation_term": str(config["model"]["validation_term"]),
        },
    )

    write_dataframe(frame, paths["ml_ready"] / "features.parquet")
    write_dataframe(scored, paths["ml_ready"] / "test_predictions.parquet")
    write_json(features.to_manifest(), paths["metadata"] / "feature_contract.json")
    write_json(metrics, reports / "metrics.json")
    write_dataframe(leaderboard, reports / "leaderboard.csv", fmt="csv")
    write_dataframe(analysis, reports / "threshold_analysis.csv", fmt="csv")
    write_dataframe(importance, reports / "feature_importance.csv", fmt="csv")
    write_dataframe(dependence, reports / "partial_dependence.csv", fmt="csv")
    write_dataframe(
        pd.DataFrame(metrics["slices"]), reports / "slice_performance.csv", fmt="csv"
    )
    write_dataframe(
        pd.DataFrame(metrics["deciles"]), reports / "decile_lift.csv", fmt="csv"
    )
    write_json(bundle.manifest, paths["metadata"] / "model_manifest.json")

    # -- 8. figures -------------------------------------------------------
    figure_paths = {
        "roc_pr": plots.roc_pr_curves(test_frame[TARGET_COLUMN], test_probabilities, figures / "model_roc_pr.png"),
        "calibration": plots.calibration_plot(test_frame[TARGET_COLUMN], test_probabilities, figures / "model_calibration.png"),
        "confusion": plots.confusion_plot(test_frame[TARGET_COLUMN], test_probabilities, threshold, figures / "model_confusion.png"),
        "threshold": plots.threshold_tradeoff(analysis, threshold, figures / "model_threshold.png"),
        "importance": plots.feature_importance_plot(importance, figures / "model_importance.png"),
        "deciles": plots.decile_lift_plot(pd.DataFrame(metrics["deciles"]), figures / "model_deciles.png"),
        "risk_distribution": plots.risk_distribution(test_frame[TARGET_COLUMN], test_probabilities, threshold, figures / "model_risk_distribution.png"),
        "slices": plots.slice_plot(pd.DataFrame(metrics["slices"]), figures / "model_slices.png"),
    }
    metrics["figures"] = {name: str(path) for name, path in figure_paths.items()}
    write_json(metrics, reports / "metrics.json")

    summary = TrainResult(
        model_version=version,
        algorithm=best_name,
        threshold=threshold,
        pipeline=final_model,
        leaderboard=leaderboard,
        metrics=metrics,
        predictions=scored,
        importance=importance,
        paths={name: str(path) for name, path in figure_paths.items()},
        duration_seconds=time.perf_counter() - started,
        calibration=calibration,
    )

    # -- 9. experiment tracking ------------------------------------------
    if track:
        with ExperimentTracker(paths["mlruns"], "northfield-student-risk") as tracker:
            tracker.set_tags(
                {
                    "project": config["project"]["name"],
                    "algorithm": best_name,
                    "test_term": str(config["model"]["test_term"]),
                    "calibration": calibration,
                    "git_commit": _git_commit(),
                }
            )
            tracker.log_params(as_flat_dict(config))
            tracker.log_params({"selected_model": best_name, "threshold": threshold})
            tracker.log_metrics(
                {
                    **{f"test_{key}": value for key, value in metrics["probability"].items()},
                    **{f"threshold_{key}": value for key, value in metrics["at_threshold"].items()},
                    **{f"capacity_{key}": value for key, value in metrics["at_capacity"].items()},
                }
            )
            tracker.log_dict(metrics, "metrics.json")
            for path in (
                reports / "leaderboard.csv",
                reports / "threshold_analysis.csv",
                reports / "feature_importance.csv",
            ):
                tracker.log_artifact(path)
            for path in figure_paths.values():
                tracker.log_artifact(path)
            tracker.log_artifact(paths["models"] / "risk_model.joblib")
            tracker.log_model(final_model)
            summary_run_id = tracker.run_id
    else:
        summary_run_id = None

    _append_run_summary(reports, summary, run_id=summary_run_id, snapshot=config["data"]["snapshot_date"])
    return summary


def _append_run_summary(
    reports: Path, summary: TrainResult, *, run_id: str | None, snapshot: str
) -> None:
    row = {
        "run_id": run_id or "local",
        "trained_at": utc_now_iso(),
        "snapshot_date": snapshot,
        **summary.summary(),
    }
    path = reports / "runs_summary.csv"
    frame = pd.DataFrame([row])
    if path.exists():
        try:
            previous = pd.read_csv(path)
            frame = pd.concat([previous, frame], ignore_index=True)
        except Exception:  # pragma: no cover
            pass
    write_dataframe(frame, path, fmt="csv")


def _git_commit() -> str:
    try:
        import subprocess

        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # pragma: no cover
        return "unknown"
