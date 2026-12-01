"""The warehouse and scoring API contract."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aurora.api import app as api_module
from aurora.api.source import SourceRepository

API_KEY = {"X-API-Key": "northfield-demo-key"}


@pytest.fixture(scope="module")
def client(source_export):
    repository = SourceRepository(root=source_export, version="v1")
    original = api_module._repository
    api_module._repository = lambda: repository
    api_module._table.cache_clear()
    with TestClient(api_module.app) as test_client:
        yield test_client
    api_module._repository = original
    api_module._table.cache_clear()


class _StubPipeline:
    def __init__(self, probabilities):
        self._probabilities = probabilities

    def predict_proba(self, frame):
        probabilities = np.asarray(self._probabilities[: len(frame)], dtype=float)
        return np.column_stack([1 - probabilities, probabilities])


class _StubBundle:
    version = "v-test"
    threshold = 0.5
    feature_columns = ["prior_gpa", "att_mean"]

    def __init__(self):
        self.pipeline = _StubPipeline([0.91, 0.08])


def test_health_is_public(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["tables"] >= 11
    assert payload["dataset_version"] == "v1"


def test_tables_requires_api_key(client):
    assert client.get("/v1/tables").status_code == 401
    assert client.get("/v1/tables", headers={"X-API-Key": "wrong"}).status_code == 401


def test_catalogue_lists_every_table(client):
    response = client.get("/v1/tables", headers=API_KEY)
    assert response.status_code == 200
    tables = {row["table"] for row in response.json()}
    assert {"students", "enrolments", "assessments", "term_outcomes"} <= tables
    assert len(tables) == 11


def test_pagination_returns_requested_page(client):
    response = client.get("/v1/tables/students?limit=5&offset=10", headers=API_KEY)
    assert response.status_code == 200
    payload = response.json()
    assert payload["limit"] == 5 and payload["offset"] == 10
    assert len(payload["rows"]) == min(5, payload["total"] - 10)
    assert payload["total"] > 0
    assert payload["dataset_version"] == "v1"


def test_page_rows_are_dicts(client):
    rows = client.get("/v1/tables/programs?limit=2", headers=API_KEY).json()["rows"]
    assert rows and isinstance(rows[0], dict)
    assert "program_id" in rows[0]


def test_unknown_table_is_404(client):
    assert client.get("/v1/tables/unicorns", headers=API_KEY).status_code == 404


def test_offset_beyond_length_is_416(client):
    response = client.get("/v1/tables/programs?offset=10_000_000", headers=API_KEY)
    assert response.status_code in {416, 422}
    if response.status_code == 416:
        assert "beyond" in response.json()["detail"]


def test_schema_endpoint(client):
    response = client.get("/v1/tables/students/schema", headers=API_KEY)
    assert response.status_code == 200
    payload = response.json()
    assert payload["table"] == "students"
    assert payload["rows"] > 0
    assert len(payload["columns"]) > 0


def test_snapshot_manifest(client):
    response = client.get("/v1/snapshot", headers=API_KEY)
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset_version"] == "v1"
    assert "tables" in payload


def test_scoring_returns_predictions(client, monkeypatch):
    monkeypatch.setattr(api_module, "_load_model", lambda: _StubBundle())
    response = client.post(
        "/v1/risk/score",
        headers=API_KEY,
        json={"records": [
            {"prior_gpa": 3.4, "att_mean": 0.9, "student_id": "NSU-1", "term_name": "2026-Spring"},
            {"prior_gpa": 1.8, "att_mean": 0.4, "student_id": "NSU-2", "term_name": "2026-Spring"},
        ]},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_version"] == "v-test"
    assert payload["scored"] == 2
    assert payload["predictions"][0]["flagged"] is True
    assert payload["predictions"][1]["flagged"] is False
    assert 0 <= payload["predictions"][0]["risk_probability"] <= 1


def test_scoring_without_model_is_503(client, monkeypatch):
    monkeypatch.setattr(api_module, "_load_model", lambda: None)
    response = client.post(
        "/v1/risk/score", headers=API_KEY, json={"records": [{"prior_gpa": 3.0}]}
    )
    assert response.status_code == 503


def test_scoring_rejects_missing_features(client, monkeypatch):
    monkeypatch.setattr(api_module, "_load_model", lambda: _StubBundle())
    response = client.post(
        "/v1/risk/score", headers=API_KEY, json={"records": [{"prior_gpa": 3.0}]}
    )
    assert response.status_code == 422
    assert "Missing" in response.json()["detail"]


def test_scoring_rejects_empty_batch(client, monkeypatch):
    monkeypatch.setattr(api_module, "_load_model", lambda: _StubBundle())
    response = client.post("/v1/risk/score", headers=API_KEY, json={"records": []})
    assert response.status_code == 422
