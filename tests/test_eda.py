"""Exploratory data analysis: the profile and every figure must be produced."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from aurora.eda.profile import (
    build_profile,
    correlation_matrix,
    label_reasons,
    missingness,
    numeric_summary,
    target_balance,
)
from aurora.eda.report import generate_eda


def test_profile_has_every_section(cleaned, config):
    profile = build_profile(cleaned.tables, config)
    for key in ("generated_at", "snapshot_date", "tables", "target_balance", "numeric_summary", "missingness", "correlation"):
        assert key in profile, key
    json.dumps(profile)
    assert profile["totals"]["rows"] > 0
    assert len(profile["tables"]) == len(cleaned.tables)


def test_target_balance_is_per_term(cleaned, config):
    table = target_balance(cleaned.tables["term_outcomes"], list(config["data"]["terms"]))
    assert len(table) == len(config["data"]["terms"]) + 1  # plus "All terms"
    assert table["rate"].between(0, 1).all()
    assert {"term", "students", "at_risk", "rate"} <= set(table.columns)


def test_label_reasons_sum_to_one(cleaned):
    reasons = label_reasons(cleaned.tables["term_outcomes"])
    assert reasons["share"].sum() == pytest.approx(1.0, abs=1e-6)
    assert set(reasons["reason"]).issuperset({"on_track"})


def test_numeric_summary_is_bounded(cleaned):
    summary = numeric_summary(cleaned.tables)
    assert not summary.empty
    assert {"table", "column", "count", "mean", "median", "min", "max"} <= set(summary.columns)
    assert (summary["count"] > 0).all()
    assert summary["missing"].ge(0).all()


def test_missingness_reports_rates(cleaned):
    table = missingness(cleaned.tables)
    assert not table.empty
    assert table["null_rate"].between(0, 1).all()


def test_correlation_matrix_is_valid(cleaned):
    matrix = correlation_matrix(cleaned.tables["term_outcomes"], ["term_gpa", "credits_earned", "courses_withdrawn"])
    assert matrix.shape[0] == matrix.shape[1]
    assert (matrix.abs() <= 1 + 1e-9).all().all()


def test_generate_eda_writes_report_and_figures(cleaned, config, tmp_path):
    from pathlib import Path

    figures = tmp_path / "figures"
    reports = tmp_path / "reports"
    result = generate_eda(cleaned.tables, config, figures_dir=figures, reports_dir=reports)
    assert (reports / "eda_report.html").exists()
    assert (reports / "eda_profile.json").exists()
    assert len(result["figures"]) >= 10
    for name, path in result["figures"].items():
        image = Path(path)
        assert image.exists(), name
        assert image.stat().st_size > 1000, name
    html = (reports / "eda_report.html").read_text(encoding="utf-8")
    assert "Northfield" in html
    assert "data:image/png;base64," in html
