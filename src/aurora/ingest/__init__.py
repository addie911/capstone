"""Landing-zone ingestion."""

from aurora.ingest.pipeline import (
    IngestResult,
    ingest_snapshot,
    latest_snapshot,
    load_snapshot,
)

__all__ = ["IngestResult", "ingest_snapshot", "latest_snapshot", "load_snapshot"]
