"""Dependency-free class balancing.

The reference environment blocks the native extensions shipped with
``imbalanced-learn``, so the platform implements the two resamplers it needs
directly. Both operate on the already-encoded numeric matrix produced by the
preprocessing step, which keeps them framework-independent and easy to test.

* :func:`random_oversample` duplicates minority rows.
* :func:`smote_oversample` interpolates between a minority row and one of its
  k nearest minority neighbours (Chawla et al., 2002).

:class:`SampledClassifier` wraps any scikit-learn estimator so resampling can
live inside a normal ``Pipeline`` and only ever touch the training fold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_is_fitted


def _matrix(X: Any) -> np.ndarray:
    return np.asarray(X, dtype=float)


def _counts(y: np.ndarray) -> dict[Any, int]:
    values, counts = np.unique(y, return_counts=True)
    return {value: int(count) for value, count in zip(values, counts, strict=True)}


def random_oversample(
    X: Any, y: Any, *, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    X = _matrix(X)
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)
    counts = _counts(y)
    if len(counts) < 2:
        return X, y
    target = max(counts.values())
    extra_X = [X]
    extra_y = [y]
    for label, count in counts.items():
        if count >= target:
            continue
        indices = np.flatnonzero(y == label)
        chosen = rng.choice(indices, size=target - count, replace=True)
        extra_X.append(X[chosen])
        extra_y.append(y[chosen])
    return np.vstack(extra_X), np.concatenate(extra_y)


def smote_oversample(
    X: Any,
    y: Any,
    *,
    k_neighbors: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    X = _matrix(X)
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)
    counts = _counts(y)
    if len(counts) < 2:
        return X, y
    target = max(counts.values())

    synthetic_X: list[np.ndarray] = []
    synthetic_y: list[np.ndarray] = []
    for label, count in counts.items():
        if count >= target or count < 2:
            continue
        minority = X[y == label]
        neighbours = min(k_neighbors, len(minority) - 1)
        if neighbours < 1:
            continue
        model = NearestNeighbors(n_neighbors=neighbours + 1).fit(minority)
        _, indices = model.kneighbors(minority)
        # Column 0 is the point itself; the remaining columns are neighbours.
        indices = indices[:, 1:]
        needed = target - count
        base = rng.integers(0, len(minority), size=needed)
        partner = indices[base, rng.integers(0, neighbours, size=needed)]
        gap = rng.random((needed, 1))
        synthetic = minority[base] + gap * (minority[partner] - minority[base])
        synthetic_X.append(synthetic)
        synthetic_y.append(np.full(needed, label))

    if not synthetic_X:
        return X, y
    return np.vstack([X, *synthetic_X]), np.concatenate([y, *synthetic_y])


class SampledClassifier(ClassifierMixin, BaseEstimator):
    """Fit an estimator on a resampled training set.

    Parameters
    ----------
    estimator:
        Any classifier exposing ``fit`` / ``predict_proba``.
    strategy:
        ``"none"``, ``"random"`` or ``"smote"``.
    k_neighbors:
        Neighbour count for SMOTE.
    random_state:
        Seed for reproducibility.
    """

    def __init__(
        self,
        estimator: Any = None,
        strategy: str = "none",
        k_neighbors: int = 5,
        random_state: int = 42,
    ):
        self.estimator = estimator
        self.strategy = strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def fit(self, X: Any, y: Any, **fit_params: Any) -> "SampledClassifier":
        y_array = np.asarray(y)
        X_fit, y_fit = X, y_array
        if self.strategy == "random":
            X_fit, y_fit = random_oversample(X, y_array, random_state=self.random_state)
        elif self.strategy == "smote":
            X_fit, y_fit = smote_oversample(
                X, y_array, k_neighbors=self.k_neighbors, random_state=self.random_state
            )
        elif self.strategy != "none":
            raise ValueError(f"Unknown strategy: {self.strategy!r}")
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X_fit, y_fit, **fit_params)
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = getattr(self.estimator_, "n_features_in_", np.asarray(X).shape[1])
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    @property
    def feature_importances_(self) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        if not hasattr(self.estimator_, "feature_importances_"):
            raise AttributeError("The wrapped estimator exposes no feature_importances_")
        return self.estimator_.feature_importances_
