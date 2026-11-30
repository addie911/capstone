"""Cached data access for the dashboard.

Everything the dashboard shows is produced by the pipeline; this module only
loads it. Missing artefacts degrade into empty frames plus a flag so each page
can show an actionable "run the pipeline" message instead of a stack trace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from aurora.config import load_config, resolve_paths
from aurora.models.registry import ModelBundle, ModelRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class Inventory:
    """Which optional artefacts currently exist on disk."""

    features: bool = False
    predictions: bool = False
    model: bool = False
    metrics: bool = False
    quality: bool = False
    clean_tables: bool = False
    eda: bool = False

    @property
    def ready_for_modelling(self) -> bool:
        return self.metrics and self.model

    def missing(self) -> list[str]:
        labels = {
            "features": "feature table",
            "predictions": "test predictions",
            "model": "registered model",
            "metrics": "metrics report",
            "quality": "quality reports",
            "clean_tables": "cleaned tables",
            "eda": "EDA report",
        }
        return [label for key, label in labels.items() if not getattr(self, key)]


@st.cache_resource(show_spinner=False)
def get_config() -> dict[str, Any]:
    return load_config()


@st.cache_resource(show_spinner=False)
def get_paths() -> dict[str, Path]:
    return resolve_paths(get_config())


@st.cache_data(show_spinner=False)
def get_inventory() -> Inventory:
    paths = get_paths()
    config = get_config()
    return Inventory(
        features=(paths["ml_ready"] / "features.parquet").exists(),
        predictions=(paths["ml_ready"] / "test_predictions.parquet").exists(),
        model=(paths["models"] / "latest.json").exists(),
        metrics=(paths["reports"] / "metrics.json").exists(),
        quality=(paths["reports"] / "quality_report_raw.json").exists(),
        clean_tables=any(paths["data_clean"].glob("*.parquet")),
        eda=(paths["reports"] / "eda_report.html").exists()
        and bool(config),
    )


@st.cache_data(show_spinner="Loading feature table...")
def features() -> pd.DataFrame:
    path = get_paths()["ml_ready"] / "features.parquet"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    frame["term_name"] = frame["term_name"].astype(str)
    return frame


@st.cache_data(show_spinner="Loading test predictions...")
def test_predictions() -> pd.DataFrame:
    path = get_paths()["ml_ready"] / "test_predictions.parquet"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    frame["term_name"] = frame["term_name"].astype(str)
    return frame


@st.cache_resource(show_spinner="Loading registered model...")
def model_bundle() -> ModelBundle | None:
    paths = get_paths()
    try:
        return ModelRegistry(paths["models"]).load()
    except (FileNotFoundError, KeyError, OSError):
        return None


@st.cache_data(show_spinner="Scoring every student-term with the registered model...")
def score_all() -> pd.DataFrame:
    """Attach risk scores to every row using the registered model.

    The dashboard reads the *same* pipeline the API serves, so what an advisor
    sees is exactly what a nightly batch job would flag.
    """
    frame = features()
    if frame.empty:
        return frame
    bundle = model_bundle()
    if bundle is None:
        return _from_predictions(frame)
    columns = bundle.feature_columns
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        return _from_predictions(frame)
    scored = frame.copy()
    probabilities = bundle.pipeline.predict_proba(scored[columns])[:, 1]
    scored["risk_probability"] = np.round(probabilities, 6)
    scored["flagged"] = scored["risk_probability"] >= bundle.threshold
    scored["risk_tier"] = scored["risk_probability"].map(
        lambda value: _tier(float(value), bundle.threshold)
    )
    return scored


def _from_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    predictions = test_predictions()
    if predictions.empty:
        frame = frame.copy()
        frame["risk_probability"] = np.nan
        frame["flagged"] = False
        frame["risk_tier"] = "n/a"
        return frame
    keep = ["student_id", "term_name", "risk_probability", "flagged", "risk_tier"]
    merged = frame.drop(columns=[c for c in keep if c in frame.columns], errors="ignore").merge(
        predictions[keep], on=["student_id", "term_name"], how="left"
    )
    merged["flagged"] = merged["flagged"].fillna(False).astype(bool)
    merged["risk_tier"] = merged["risk_tier"].fillna("n/a")
    return merged


def _tier(probability: float, threshold: float) -> str:
    if probability >= max(threshold, 0.55):
        return "High"
    if probability >= max(threshold * 0.65, 0.20):
        return "Medium"
    return "Low"


@st.cache_data(show_spinner=False)
def metrics() -> dict[str, Any]:
    path = get_paths()["reports"] / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def quality(label: str = "raw") -> dict[str, Any]:
    path = get_paths()["reports"] / f"quality_report_{label}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def report_csv(name: str) -> pd.DataFrame:
    path = get_paths()["reports"] / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def leaderboard() -> pd.DataFrame:
    return report_csv("leaderboard.csv")


@st.cache_data(show_spinner=False)
def threshold_analysis() -> pd.DataFrame:
    return report_csv("threshold_analysis.csv")


@st.cache_data(show_spinner=False)
def feature_importance() -> pd.DataFrame:
    return report_csv("feature_importance.csv")


@st.cache_data(show_spinner=False)
def slice_performance() -> pd.DataFrame:
    return report_csv("slice_performance.csv")


@st.cache_data(show_spinner=False)
def decile_lift() -> pd.DataFrame:
    return report_csv("decile_lift.csv")


@st.cache_data(show_spinner=False)
def partial_dependence() -> pd.DataFrame:
    return report_csv("partial_dependence.csv")


@st.cache_data(show_spinner=False)
def cleaning_actions() -> pd.DataFrame:
    return report_csv("cleaning_actions.csv")


@st.cache_data(show_spinner=False)
def feature_summary() -> pd.DataFrame:
    return report_csv("feature_summary.csv")


@st.cache_data(show_spinner="Loading student records...")
def students() -> pd.DataFrame:
    path = get_paths()["data_clean"] / "students.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def feature_dictionary() -> pd.DataFrame:
    path = get_paths()["metadata"] / "data_dictionary.json"
    if not path.exists():
        return pd.DataFrame()
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for spec in payload:
        table = spec.get("table") or spec.get("name")
        for column in spec.get("columns") or []:
            if isinstance(column, str):
                rows.append({"table": table, "column": column, "dtype": "", "description": ""})
                continue
            rows.append(
                {
                    "table": table,
                    "column": column.get("name", ""),
                    "dtype": column.get("dtype", ""),
                    "description": column.get("description", ""),
                    "unit": column.get("unit") or "",
                    "sensitive": bool(column.get("sensitive", False)),
                }
            )
    return pd.DataFrame(rows)


def term_order() -> list[str]:
    return list(get_config()["data"]["terms"])


def current_term() -> str:
    return str(get_config()["dashboard"]["default_term"])
