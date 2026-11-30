"""Feature selection with an auditable report.

Three complementary views are produced:

* correlation pruning removes near-duplicate numeric columns;
* mutual information ranks how much each feature tells us about the label;
* permutation importance measures how much the fitted model *uses* a feature.

The final list is the union of a protected core, the correlation survivors and
the top-k features by permutation importance. Nothing is dropped silently.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance

from aurora.features.pipeline import build_preprocessor

#: Features that stay in the model regardless of ranking (domain requirements).
PROTECTED_FEATURES = [
    "prior_gpa",
    "early_mark_mean",
    "att_mean",
    "lms_active_days_mean",
    "has_prior_term",
]


def correlation_prune(
    frame: pd.DataFrame, numeric: list[str], threshold: float = 0.95
) -> tuple[list[str], list[dict[str, Any]]]:
    available = [column for column in numeric if column in frame.columns]
    if len(available) < 2:
        return available, []
    matrix = frame[available].apply(pd.to_numeric, errors="coerce").corr().abs()
    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    for column in available:
        redundant = None
        for keeper in kept:
            value = matrix.loc[column, keeper]
            if pd.notna(value) and value >= threshold:
                redundant = keeper
                break
        if redundant is None:
            kept.append(column)
        else:
            dropped.append(
                {
                    "feature": column,
                    "correlated_with": redundant,
                    "correlation": round(float(matrix.loc[column, redundant]), 4),
                }
            )
    return kept, dropped


def mutual_information(
    frame: pd.DataFrame, features: list[str], categorical: list[str], target: str, seed: int = 42
) -> pd.DataFrame:
    numeric = [column for column in features if column not in categorical]
    data = frame[features + [target]].copy()
    y = pd.to_numeric(data[target], errors="coerce").fillna(0).astype(int)
    preprocessor = build_preprocessor(categorical, numeric)
    matrix = preprocessor.fit_transform(data[features])
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    scores = mutual_info_classif(matrix, y, discrete_features=False, random_state=seed)
    encoded = pd.DataFrame({"encoded": names, "score": scores})
    encoded["base"] = encoded["encoded"].apply(lambda name: _base_feature(name, features))
    aggregated = encoded.groupby("base", as_index=False)["score"].max().rename(columns={"score": "mutual_information"})
    return aggregated.sort_values("mutual_information", ascending=False).reset_index(drop=True)


def _base_feature(encoded_name: str, features: list[str]) -> str:
    if encoded_name in features:
        return encoded_name
    best = encoded_name
    for feature in features:
        if encoded_name.startswith(f"{feature}_"):
            if len(feature) > len(best) or best == encoded_name:
                best = feature
    return best


def permutation_scores(
    pipeline: Any,
    validation: pd.DataFrame,
    features: list[str],
    target: str,
    *,
    repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    X = validation[features]
    y = pd.to_numeric(validation[target], errors="coerce").fillna(0).astype(int)
    result = permutation_importance(
        pipeline,
        X,
        y,
        scoring="average_precision",
        n_repeats=repeats,
        random_state=seed,
        n_jobs=1,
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


def select_features(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
    categorical: list[str],
    target: str,
    pipeline: Any,
    *,
    top_k: int = 40,
    correlation_threshold: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    numeric = [column for column in features if column not in categorical]
    kept_numeric, dropped_correlated = correlation_prune(train, numeric, threshold=correlation_threshold)
    survivors = [column for column in features if column not in {row["feature"] for row in dropped_correlated}]

    mi = mutual_information(train, survivors, categorical, target, seed=seed)
    try:
        importance = permutation_scores(pipeline, validation, survivors, target, seed=seed)
    except Exception:  # pragma: no cover - fall back to MI if scoring is unavailable
        importance = mi.rename(columns={"mutual_information": "importance_mean"}).assign(importance_std=0.0)

    report = importance.merge(mi, left_on="feature", right_on="base", how="outer")
    report["feature"] = report["feature"].fillna(report["base"])
    report = report.drop(columns=["base"]).fillna({"importance_mean": 0.0, "importance_std": 0.0, "mutual_information": 0.0})

    ranked = report.sort_values(
        ["importance_mean", "mutual_information"], ascending=False
    )["feature"].tolist()
    selected: list[str] = []
    for feature in PROTECTED_FEATURES + ranked:
        if feature in survivors and feature not in selected:
            selected.append(feature)
    selected = selected[: max(top_k, len(PROTECTED_FEATURES))]
    selected_set = set(selected)
    report["selected"] = report["feature"].isin(selected_set)
    dropped_rank = [feature for feature in ranked if feature not in selected_set]

    return {
        "selected": selected,
        "dropped_correlated": dropped_correlated,
        "dropped_low_rank": dropped_rank,
        "report": report.sort_values("importance_mean", ascending=False).reset_index(drop=True),
        "correlation_threshold": correlation_threshold,
        "top_k": top_k,
    }
