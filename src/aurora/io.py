"""File I/O, content hashing and lightweight dataset versioning.

The platform needs the same guarantees DVC provides (immutable snapshots, a
lineage graph, content hashes) without requiring an external service, because
the whole project must run from a clean clone on a laptop.

Layout produced by :class:`VersionStore`::

    data/<stage>/<asset>/<version>/data.parquet
    data/<stage>/<asset>/<version>/meta.json
    data/versions.json          # index of every committed asset

``version`` is ``vNNN_<content-hash prefix>``, so the folder name alone proves
which bytes were used to produce a result.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

import pandas as pd

Format = Literal["parquet", "csv", "json"]


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------
def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_dataframe(df: pd.DataFrame) -> str:
    """Stable content hash of a DataFrame (dtype + index + values)."""
    hashed = pd.util.hash_pandas_object(df, index=True).to_numpy()
    header = "|".join(f"{col}:{df[col].dtype}" for col in df.columns)
    return sha256_bytes(header.encode("utf-8") + hashed.tobytes())


def short_hash(value: str, length: int = 8) -> str:
    return value[:length]


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------
def _json_default(obj: Any) -> Any:
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")


def write_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=indent, default=_json_default, ensure_ascii=False)
    os.replace(tmp, path)
    return path


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------
def write_dataframe(df: pd.DataFrame, path: str | Path, fmt: Format = "parquet") -> Path:
    """Write atomically so a crashed run can never leave a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = f".{fmt}"
    tmp = path.with_name(path.stem + f".tmp{suffix}")
    if fmt == "parquet":
        df.to_parquet(tmp, index=False)
    elif fmt == "csv":
        df.to_csv(tmp, index=False, encoding="utf-8")
    elif fmt == "json":
        df.to_json(tmp, orient="records", date_format="iso", indent=2)
    else:  # pragma: no cover - guarded by typing
        raise ValueError(f"Unsupported format: {fmt}")
    os.replace(tmp, path)
    return path


def read_dataframe(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path, **kwargs)
    if path.suffix == ".csv":
        return pd.read_csv(path, **kwargs)
    if path.suffix == ".json":
        return pd.DataFrame(read_json(path))
    raise ValueError(f"Unsupported file type: {path.suffix}")


def dataframe_profile(df: pd.DataFrame) -> dict[str, Any]:
    """Cheap structural summary used in manifests and the data catalogue."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(map(str, df.columns)),
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 3),
        "null_cells": int(df.isna().sum().sum()),
    }


# ---------------------------------------------------------------------------
# Version store
# ---------------------------------------------------------------------------
@dataclass
class Manifest:
    asset: str
    version: str
    stage: str
    created_at: str
    path: str
    format: str
    sha256: str
    rows: int
    columns: int
    seed: int | None = None
    parents: list[str] = field(default_factory=list)
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VersionStore:
    """Content-addressed dataset versioning with a lineage index."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "versions.json"
        if not self.index_path.exists():
            write_json([], self.index_path)

    # -- index ------------------------------------------------------------
    def _read_index(self) -> list[dict[str, Any]]:
        try:
            data = read_json(self.index_path)
        except (FileNotFoundError, json.JSONDecodeError):
            return []
        return data if isinstance(data, list) else []

    def _append_index(self, manifest: Manifest) -> None:
        index = self._read_index()
        index.append(manifest.to_dict())
        write_json(index, self.index_path)

    def history(self, asset: str | None = None) -> list[dict[str, Any]]:
        records = self._read_index()
        if asset:
            records = [record for record in records if record["asset"] == asset]
        return sorted(records, key=lambda record: record["created_at"])

    def latest(self, asset: str, stage: str | None = None) -> dict[str, Any] | None:
        records = [
            record
            for record in self.history(asset)
            if stage is None or record["stage"] == stage
        ]
        return records[-1] if records else None

    # -- commit -----------------------------------------------------------
    def commit(
        self,
        df: pd.DataFrame,
        asset: str,
        stage: str,
        *,
        fmt: Format = "parquet",
        notes: str = "",
        parents: Iterable[str] | None = None,
        seed: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Manifest:
        """Persist ``df`` as a new immutable version and index it."""
        parent_list = list(parents or [])
        asset_dir = self.root / stage / asset
        asset_dir.mkdir(parents=True, exist_ok=True)

        existing = self.history(asset)
        next_number = len(existing) + 1
        created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

        # Write into a scratch directory first: the content hash must be computed
        # on the final bytes, but the version name embeds that hash.
        scratch = Path(tempfile.mkdtemp(dir=asset_dir))
        payload_path = write_dataframe(df, scratch / f"data.{fmt}", fmt)
        digest = sha256_file(payload_path)
        version = f"v{next_number:03d}_{short_hash(digest)}"

        version_dir = asset_dir / version
        if version_dir.exists():  # pragma: no cover - only on hash collisions
            version = f"{version}_{datetime.now().strftime('%H%M%S')}"
            version_dir = asset_dir / version
        version_dir.mkdir(parents=True, exist_ok=False)
        os.replace(payload_path, version_dir / f"data.{fmt}")
        scratch.rmdir()

        profile = dataframe_profile(df)
        manifest = Manifest(
            asset=asset,
            version=version,
            stage=stage,
            created_at=created_at,
            path=str((version_dir / f"data.{fmt}").relative_to(self.root)),
            format=fmt,
            sha256=digest,
            rows=profile["rows"],
            columns=profile["columns"],
            seed=seed,
            parents=parent_list,
            notes=notes,
            extra={**(extra or {}), "column_names": profile["column_names"]},
        )
        write_json(manifest.to_dict(), version_dir / "meta.json")
        self._append_index(manifest)
        return manifest

    def path_for(self, manifest: dict[str, Any]) -> Path:
        return self.root / manifest["path"]

    def load(self, asset: str, stage: str | None = None, version: str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Load a committed asset (latest by default) with its manifest."""
        if version:
            matches = [rec for rec in self.history(asset) if rec["version"] == version]
            if not matches:
                raise FileNotFoundError(f"{asset}:{version} not found in {self.root}")
            manifest = matches[-1]
        else:
            manifest = self.latest(asset, stage)
            if manifest is None:
                raise FileNotFoundError(f"No committed version for {asset!r}")
        return read_dataframe(self.path_for(manifest)), manifest


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
