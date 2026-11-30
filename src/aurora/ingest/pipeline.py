"""Ingestion: pull the source API into an immutable landing snapshot.

The landing zone is append-only by construction: each run gets its own snapshot
directory, every file is hashed, and a manifest records the API latency, page
count and source version. Downstream stages read the snapshot, never the API.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from aurora.api.client import WarehouseClient
from aurora.config import resolve_paths
from aurora.io import read_json, sha256_file, utc_now_iso, write_json


@dataclass
class IngestResult:
    snapshot_id: str
    directory: Path
    manifest: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    duration_seconds: float

    @property
    def row_counts(self) -> dict[str, int]:
        return {name: int(len(frame)) for name, frame in self.tables.items()}


def _next_snapshot_id(root: Path, snapshot_date: str) -> str:
    base = snapshot_date
    if not (root / "snapshots" / base).exists():
        return base
    counter = 2
    while (root / "snapshots" / f"{base}-r{counter}").exists():
        counter += 1
    return f"{base}-r{counter}"


def ingest_snapshot(
    config: dict[str, Any],
    *,
    client: WarehouseClient | None = None,
    snapshot_id: str | None = None,
) -> IngestResult:
    """Fetch every table from the API and write a hashed landing snapshot."""
    started = time.perf_counter()
    paths = resolve_paths(config)
    root = paths["data_raw"]
    snapshot_date = str(config["data"]["snapshot_date"])

    client = client or WarehouseClient(
        base_url=str(config["api"]["base_url"]),
        api_key=str(config["api"]["api_key"]),
        page_size=int(config["api"]["page_size"]),
        timeout=float(config["api"]["timeout_seconds"]),
        max_retries=int(config["api"]["max_retries"]),
    )

    health = client.health()
    tables: dict[str, pd.DataFrame] = {}
    for table, frame in client.iter_tables():
        tables[table] = frame

    snapshot_id = snapshot_id or _next_snapshot_id(root, snapshot_date)
    directory = root / "snapshots" / snapshot_id
    directory.mkdir(parents=True, exist_ok=False)

    inventory: dict[str, Any] = {}
    for table, frame in tables.items():
        path = directory / f"{table}.csv"
        frame.to_csv(path, index=False, encoding="utf-8")
        inventory[table] = {
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "column_names": [str(column) for column in frame.columns],
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }

    duration = time.perf_counter() - started
    manifest = {
        "snapshot_id": snapshot_id,
        "dataset_version": health.get("dataset_version", config["api"]["snapshot_version"]),
        "snapshot_date": snapshot_date,
        "source": config["source"]["name"],
        "source_url": config["api"]["base_url"],
        "fetched_at": utc_now_iso(),
        "api": client.stats.as_dict(),
        "seed": config["project"]["seed"],
        "tables": inventory,
        "total_rows": int(sum(item["rows"] for item in inventory.values())),
        "total_bytes": int(sum(item["bytes"] for item in inventory.values())),
        "duration_seconds": round(duration, 3),
    }
    write_json(manifest, directory / "manifest.json")
    write_json({"snapshot_id": snapshot_id}, root / "snapshots" / "LATEST.json")

    return IngestResult(
        snapshot_id=snapshot_id,
        directory=directory,
        manifest=manifest,
        tables=tables,
        duration_seconds=duration,
    )


def latest_snapshot(config: dict[str, Any]) -> str:
    paths = resolve_paths(config)
    pointer = paths["data_raw"] / "snapshots" / "LATEST.json"
    if not pointer.exists():
        raise FileNotFoundError(
            "No ingested snapshot found. Run `python -m aurora.cli ingest` after starting the API."
        )
    return str(read_json(pointer)["snapshot_id"])


def load_snapshot(config: dict[str, Any], snapshot_id: str | None = None) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load a landing snapshot (latest by default) into memory."""
    paths = resolve_paths(config)
    snapshot_id = snapshot_id or latest_snapshot(config)
    directory = paths["data_raw"] / "snapshots" / snapshot_id
    manifest = read_json(directory / "manifest.json")
    tables: dict[str, pd.DataFrame] = {}
    for table in manifest["tables"]:
        path = directory / f"{table}.csv"
        # Type inference on read keeps numeric columns numeric while leaving
        # genuinely mixed columns (e.g. "78%") as object for the quality layer.
        tables[table] = pd.read_csv(path, low_memory=False, keep_default_na=False, na_values=[""])
    return tables, manifest
