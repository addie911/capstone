"""The quality engine must catch the injected defects and score the repair."""

from __future__ import annotations

from aurora.quality.checks import run_quality_checks


def test_raw_data_fails_some_checks(raw_tables, config):
    report = run_quality_checks(raw_tables, snapshot_date=config["data"]["snapshot_date"])
    assert report.total_checks > 100
    assert report.failing, "injected defects were not detected"
    assert report.score < 100
    assert report.row_quality < 100


def test_clean_data_passes_every_check(cleaned, config):
    report = run_quality_checks(
        cleaned.tables,
        snapshot_date=config["data"]["snapshot_date"],
        allow_extra_columns=True,
        relaxed_nulls=True,
    )
    assert report.failing == [], [result.check_id for result in report.failing]
    assert report.score == 100.0


def test_score_improves_after_cleaning(raw_tables, cleaned, config):
    snapshot = config["data"]["snapshot_date"]
    before = run_quality_checks(raw_tables, snapshot_date=snapshot)
    after = run_quality_checks(
        cleaned.tables, snapshot_date=snapshot, allow_extra_columns=True, relaxed_nulls=True
    )
    assert after.score > before.score


def test_report_payload_is_json_serialisable(raw_tables, config):
    import json

    report = run_quality_checks(raw_tables, snapshot_date=config["data"]["snapshot_date"])
    payload = report.to_dict()
    json.dumps(payload)
    assert set(payload["status_counts"]) == {"pass", "warn", "fail"}
    assert payload["total_checks"] == len(payload["results"])
    assert 0 <= payload["quality_score"] <= 100
    for dimension, score in payload["dimension_scores"].items():
        assert 0 <= score <= 100, dimension


def test_every_check_records_evidence(raw_tables, config):
    report = run_quality_checks(raw_tables, snapshot_date=config["data"]["snapshot_date"])
    for result in report.results:
        payload = result.to_dict()
        assert payload["check_id"]
        assert payload["table"]
        assert payload["dimension"]
        assert payload["status"] in {"pass", "warn", "fail"}
        assert payload["rows_failed"] <= payload["rows_checked"]
