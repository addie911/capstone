"""Data contracts and the rule-based quality engine."""

from aurora.quality.checks import QualityReport, run_quality_checks
from aurora.quality.contracts import (
    LEAKAGE_COLUMNS,
    TABLES,
    TARGET_COLUMN,
    ColumnSpec,
    TableSpec,
    data_dictionary,
)

__all__ = [
    "LEAKAGE_COLUMNS",
    "TABLES",
    "TARGET_COLUMN",
    "ColumnSpec",
    "QualityReport",
    "TableSpec",
    "data_dictionary",
    "run_quality_checks",
]
