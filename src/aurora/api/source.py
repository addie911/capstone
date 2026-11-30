"""Read-only access to the exported source warehouse.

The FastAPI service and the ingestion pipeline share this repository so that
"what the API serves" and "what the pipeline receives" can never diverge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aurora.io import read_json, sha256_file


def json_safe(value: Any) -> Any:
    """Convert pandas/numpy scalars into strict-JSON primitives."""
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return None if math.isnan(number) else number
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        return value
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    return value


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(key): json_safe(value) for key, value in row.items()} for row in df.to_dict(orient="records")]


@dataclass
class SourceRepository:
    root: Path
    version: str = "v1"

    @property
    def directory(self) -> Path:
        return Path(self.root) / self.version

    def manifest(self) -> dict[str, Any]:
        path = self.directory / "manifest.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Source export not found at {self.directory}. "
                "Run `python scripts/run_all.py --stage generate` first."
            )
        return read_json(path)

    def table_names(self) -> list[str]:
        return sorted(self.manifest()["tables"].keys())

    def _path(self, table: str) -> Path:
        path = self.directory / f"{table}.csv"
        if not path.exists():
            raise KeyError(table)
        return path

    def load(self, table: str) -> pd.DataFrame:
        return pd.read_csv(self._path(table), low_memory=False, keep_default_na=False, na_values=[""])

    def describe(self, table: str) -> dict[str, Any]:
        df = self.load(table)
        return {
            "table": table,
            "rows": int(len(df)),
            "columns": [
                {"name": str(column), "dtype": str(dtype)}
                for column, dtype in df.dtypes.items()
            ],
            "sha256": sha256_file(self._path(table)),
        }

    def snapshot(self) -> dict[str, Any]:
        manifest = self.manifest()
        return {
            "dataset_version": manifest.get("dataset_version", self.version),
            "snapshot_date": manifest.get("snapshot_date"),
            "seed": manifest.get("seed"),
            "tables": manifest.get("tables", {}),
        }
