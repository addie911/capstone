"""Pydantic contracts for the Northfield source and scoring API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "northfield-warehouse-api"
    dataset_version: str
    snapshot_date: str | None = None
    tables: int
    model_loaded: bool


class TableInfo(BaseModel):
    table: str
    rows: int
    columns: int
    sha256: str


class ColumnInfo(BaseModel):
    name: str
    dtype: str


class TableSchema(BaseModel):
    table: str
    rows: int
    columns: list[ColumnInfo]


class PageResponse(BaseModel):
    table: str
    dataset_version: str
    total: int
    limit: int
    offset: int
    rows: list[dict[str, Any]]


class ScoreRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        ..., description="Feature rows in the same shape as the ML-ready feature table."
    )


class ScoreResponse(BaseModel):
    model_version: str
    threshold: float
    scored: int
    predictions: list[dict[str, Any]]


class ErrorResponse(BaseModel):
    detail: str
