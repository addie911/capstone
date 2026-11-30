"""EDA entry points."""

from aurora.eda.profile import (
    build_profile,
    cohort_risk_rates,
    label_reasons,
    missingness,
    profile_table,
    target_balance,
)
from aurora.eda.report import generate_eda

__all__ = [
    "build_profile",
    "cohort_risk_rates",
    "generate_eda",
    "label_reasons",
    "missingness",
    "profile_table",
    "target_balance",
]
