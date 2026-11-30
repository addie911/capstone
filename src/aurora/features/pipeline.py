"""Preprocessing and candidate estimators.

The preprocessing graph is a single object so training, batch scoring and the
API all apply exactly the same imputation, scaling and encoding. Categorical
values unseen at fit time are ignored rather than crashing a nightly batch.
"""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aurora.features.resampling import SampledClassifier


def build_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=0.005),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(
    estimator: Any,
    categorical: list[str],
    numeric: list[str],
    *,
    strategy: str = "none",
    k_neighbors: int = 5,
    seed: int = 42,
) -> Pipeline:
    model: Any = estimator
    if strategy != "none":
        model = SampledClassifier(
            estimator=estimator,
            strategy=strategy,
            k_neighbors=k_neighbors,
            random_state=seed,
        )
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(categorical, numeric)),
            ("model", model),
        ]
    )


def candidate_estimators(seed: int = 42, *, fast: bool = False) -> dict[str, Any]:
    """Base estimators used for the comparison experiment."""
    n_estimators = 120 if fast else 320
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=1.0,
            solver="lbfgs",
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=None,
            min_samples_leaf=8,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150 if fast else 300,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.12,
            random_state=seed,
        ),
    }


def candidate_pipelines(
    categorical: list[str], numeric: list[str], *, seed: int = 42, fast: bool = False
) -> dict[str, Pipeline]:
    """Model zoo: each estimator plus the resampling variants worth testing."""
    pipelines: dict[str, Pipeline] = {}
    for name, estimator in candidate_estimators(seed=seed, fast=fast).items():
        pipelines[name] = build_pipeline(estimator, categorical, numeric, seed=seed)
    # Class imbalance is handled by class weights in the base models; SMOTE is
    # tested explicitly as an alternative rather than assumed to help.
    pipelines["logistic_smote"] = build_pipeline(
        candidate_estimators(seed=seed, fast=fast)["logistic_regression"],
        categorical,
        numeric,
        strategy="smote",
        seed=seed,
    )
    pipelines["random_forest_smote"] = build_pipeline(
        candidate_estimators(seed=seed, fast=fast)["random_forest"],
        categorical,
        numeric,
        strategy="smote",
        seed=seed,
    )
    return pipelines


def encoded_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    try:
        return [str(name) for name in preprocessor.get_feature_names_out()]
    except Exception:  # pragma: no cover - defensive for older sklearn
        names: list[str] = []
        for name, transformer, columns in preprocessor.transformers_:
            if name == "remainder":
                continue
            if hasattr(transformer, "get_feature_names_out") and not isinstance(columns, str):
                try:
                    names.extend(str(item) for item in transformer.get_feature_names_out(columns))
                    continue
                except Exception:
                    pass
            names.extend(str(column) for column in columns if not isinstance(columns, str))
        return names
