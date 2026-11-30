"""Northfield warehouse source API and student-risk scoring service.

Two capabilities in one service, mirroring how a university data platform is
deployed in practice:

* ``/v1/tables/*`` serves the raw warehouse extract page by page, behind an API
  key, with a versioned dataset id and content hashes.
* ``/v1/risk/score`` loads the registered churn/risk pipeline and scores a batch
  of feature rows.

Run locally::

    uvicorn aurora.api.app:app --port 8010
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from aurora.api.schemas import (
    HealthResponse,
    PageResponse,
    ScoreRequest,
    ScoreResponse,
    TableInfo,
    TableSchema,
)
from aurora.api.source import SourceRepository, records
from aurora.config import load_config, resolve_paths
from aurora.models.registry import ModelRegistry

MAX_PAGE_SIZE = 5000


@lru_cache(maxsize=1)
def _settings() -> dict[str, Any]:
    return load_config()


@lru_cache(maxsize=1)
def _repository() -> SourceRepository:
    config = _settings()
    paths = resolve_paths(config)
    return SourceRepository(root=paths["data_raw"] / "source", version=config["api"]["snapshot_version"])


@lru_cache(maxsize=8)
def _table(table: str) -> pd.DataFrame:
    try:
        return _repository().load(table)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=f"Unknown table: {table}") from exc


@lru_cache(maxsize=1)
def _registry() -> ModelRegistry:
    return ModelRegistry(resolve_paths(_settings())["models"])


def _load_model() -> Any | None:
    try:
        return _registry().load()
    except FileNotFoundError:
        return None


def reset_caches() -> None:
    """Clear process-level caches (used by tests and after a training run)."""
    _settings.cache_clear()
    _repository.cache_clear()
    _table.cache_clear()
    _registry.cache_clear()


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    if x_api_key != _settings()["api"]["api_key"]:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")


app = FastAPI(
    title="Northfield University - Warehouse & Risk API",
    version="1.0.0",
    description=(
        "Serves the versioned student-success warehouse extract and scores cohorts "
        "with the registered risk model."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    repository = _repository()
    manifest = repository.manifest()
    return HealthResponse(
        dataset_version=str(manifest.get("dataset_version", "v1")),
        snapshot_date=manifest.get("snapshot_date"),
        tables=len(manifest.get("tables", {})),
        model_loaded=_load_model() is not None,
    )


@app.get("/v1/snapshot", tags=["catalogue"], dependencies=[Depends(require_api_key)])
def snapshot() -> dict[str, Any]:
    return _repository().snapshot()


@app.get("/v1/tables", response_model=list[TableInfo], tags=["catalogue"], dependencies=[Depends(require_api_key)])
def list_tables() -> list[TableInfo]:
    manifest = _repository().manifest()
    output = []
    for name, info in sorted(manifest["tables"].items()):
        output.append(
            TableInfo(
                table=name,
                rows=int(info["rows"]),
                columns=len(info.get("column_names", [])) or int(info.get("columns", 0)),
                sha256=str(info.get("sha256", "")),
            )
        )
    return output


@app.get(
    "/v1/tables/{table}/schema",
    response_model=TableSchema,
    tags=["catalogue"],
    dependencies=[Depends(require_api_key)],
)
def table_schema(table: str) -> TableSchema:
    description = _repository().describe(table)
    return TableSchema(table=table, rows=description["rows"], columns=description["columns"])


@app.get(
    "/v1/tables/{table}",
    response_model=PageResponse,
    tags=["data"],
    dependencies=[Depends(require_api_key)],
)
def table_page(
    table: str,
    limit: int = Query(default=500, ge=1, le=MAX_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
) -> PageResponse:
    frame = _table(table)
    total = int(len(frame))
    if offset > total:
        raise HTTPException(status_code=416, detail=f"offset {offset} is beyond the table length {total}")
    page = frame.iloc[offset : offset + limit]
    return PageResponse(
        table=table,
        dataset_version=str(_repository().manifest().get("dataset_version", "v1")),
        total=total,
        limit=limit,
        offset=offset,
        rows=records(page),
    )


@app.post("/v1/risk/score", response_model=ScoreResponse, tags=["model"], dependencies=[Depends(require_api_key)])
def score(request: ScoreRequest) -> ScoreResponse:
    bundle = _load_model()
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="No registered model. Run `python -m aurora.cli train` first.",
        )
    if not request.records:
        raise HTTPException(status_code=422, detail="records must contain at least one row")

    frame = pd.DataFrame(request.records)
    missing = [column for column in bundle.feature_columns if column not in frame.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing {len(missing)} required feature columns, e.g. {missing[:5]}",
        )

    matrix = frame[bundle.feature_columns]
    probabilities = bundle.pipeline.predict_proba(matrix)[:, 1]
    threshold = bundle.threshold
    predictions = []
    for index, probability in enumerate(probabilities):
        probability = float(probability)
        predictions.append(
            {
                "row": index,
                "student_id": frame.iloc[index].get("student_id"),
                "term_name": frame.iloc[index].get("term_name"),
                "risk_probability": round(probability, 6),
                "flagged": bool(probability >= threshold),
                "risk_tier": "High" if probability >= max(threshold, 0.45) else ("Medium" if probability >= threshold * 0.6 else "Low"),
            }
        )
    return ScoreResponse(
        model_version=bundle.version,
        threshold=threshold,
        scored=len(predictions),
        predictions=predictions,
    )
