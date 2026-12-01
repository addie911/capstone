"""The in-house resamplers must balance classes without breaking pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from aurora.features.resampling import (
    SampledClassifier,
    random_oversample,
    smote_oversample,
)


def _imbalanced(seed: int = 0, n_majority: int = 300, n_minority: int = 30):
    rng = np.random.default_rng(seed)
    majority = rng.normal(0.0, 1.0, (n_majority, 4))
    minority = rng.normal(2.0, 1.0, (n_minority, 4))
    X = np.vstack([majority, minority])
    y = np.concatenate([np.zeros(n_majority), np.ones(n_minority)]).astype(int)
    return X, y


def test_random_oversample_balances_classes():
    X, y = _imbalanced()
    X_res, y_res = random_oversample(X, y, random_state=1)
    counts = np.bincount(y_res)
    assert counts[0] == counts[1]
    assert len(X_res) == 2 * counts[0]


def test_random_oversample_is_reproducible():
    X, y = _imbalanced()
    first = random_oversample(X, y, random_state=7)
    second = random_oversample(X, y, random_state=7)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_smote_balances_without_duplicating():
    X, y = _imbalanced()
    X_res, y_res = smote_oversample(X, y, k_neighbors=5, random_state=2)
    assert np.bincount(y_res)[0] == np.bincount(y_res)[1]
    synthetic = X_res[len(X):]
    # Synthetic points are interpolations, so they must not equal existing rows.
    existing = {tuple(row) for row in np.round(X, 8)}
    assert all(tuple(np.round(row, 8)) not in existing for row in synthetic[:20])


def test_smote_handles_single_class():
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.zeros(10, dtype=int)
    X_res, y_res = smote_oversample(X, y)
    np.testing.assert_array_equal(X_res, X)
    np.testing.assert_array_equal(y_res, y)


def test_sampled_classifier_in_pipeline():
    X, y = _imbalanced()
    X_df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    pipeline = Pipeline(
        steps=[
            ("model", SampledClassifier(LogisticRegression(max_iter=500), strategy="smote", random_state=3))
        ]
    )
    pipeline.fit(X_df, y)
    probabilities = pipeline.predict_proba(X_df[:5])[:, 1]
    assert probabilities.shape == (5,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_sampled_classifier_unknown_strategy_rejected():
    import pytest

    X, y = _imbalanced(seed=4, n_majority=50, n_minority=10)
    with pytest.raises(ValueError):
        SampledClassifier(LogisticRegression(), strategy="magic").fit(X, y)
