"""Model persistence, training, evaluation and explainability."""

from aurora.models.evaluate import (
    add_scores,
    evaluate_predictions,
    fairness_gaps,
    slice_performance,
)
from aurora.models.explain import (
    partial_dependence_table,
    permutation_importance_table,
)
from aurora.models.metrics import (
    capacity_metrics,
    intervention_value,
    probability_metrics,
    select_threshold,
    threshold_metrics,
    threshold_table,
)
from aurora.models.registry import ModelBundle, ModelRegistry
from aurora.models.train import TrainResult, train

__all__ = [
    "ModelBundle",
    "ModelRegistry",
    "TrainResult",
    "add_scores",
    "capacity_metrics",
    "evaluate_predictions",
    "fairness_gaps",
    "intervention_value",
    "partial_dependence_table",
    "permutation_importance_table",
    "probability_metrics",
    "select_threshold",
    "slice_performance",
    "threshold_metrics",
    "threshold_table",
    "train",
]
