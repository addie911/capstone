"""Feature engineering: build, select and preprocess."""

from aurora.features.build import FeatureResult, build_features, feature_summary, temporal_split
from aurora.features.contract import (
    CENSUS_WEEK,
    FEATURE_GROUPS,
    FORBIDDEN_FEATURES,
    TARGET_COLUMN,
    all_features,
    assert_no_leakage,
    feature_dictionary,
)
from aurora.features.pipeline import (
    build_pipeline,
    build_preprocessor,
    candidate_estimators,
    candidate_pipelines,
    encoded_feature_names,
)
from aurora.features.resampling import (
    SampledClassifier,
    random_oversample,
    smote_oversample,
)
from aurora.features.selection import select_features

__all__ = [
    "CENSUS_WEEK",
    "FEATURE_GROUPS",
    "FORBIDDEN_FEATURES",
    "TARGET_COLUMN",
    "FeatureResult",
    "SampledClassifier",
    "all_features",
    "assert_no_leakage",
    "build_features",
    "build_pipeline",
    "build_preprocessor",
    "candidate_estimators",
    "candidate_pipelines",
    "encoded_feature_names",
    "feature_dictionary",
    "feature_summary",
    "random_oversample",
    "select_features",
    "smote_oversample",
    "temporal_split",
]
