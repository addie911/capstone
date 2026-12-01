"""Atomic IO, content hashing and the local version store."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from aurora.io import (
    VersionStore,
    dataframe_profile,
    read_dataframe,
    read_json,
    sha256_bytes,
    sha256_dataframe,
    sha256_file,
    write_dataframe,
    write_json,
)


def test_write_and_read_json(tmp_path):
    payload = {"alpha": 1, "nested": {"beta": [1, 2, 3]}, "when": pd.Timestamp("2026-01-01")}
    path = write_json(payload, tmp_path / "meta.json")
    assert path.exists()
    assert read_json(path)["nested"]["beta"] == [1, 2, 3]
    assert not list(tmp_path.glob("*.tmp"))


def test_dataframe_roundtrip_parquet_and_csv(tmp_path):
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    for fmt in ("parquet", "csv"):
        path = write_dataframe(frame, tmp_path / f"data.{fmt}", fmt=fmt)
        loaded = read_dataframe(path)
        assert len(loaded) == 3
        assert list(loaded.columns) == ["a", "b"]


def test_hashes_are_stable_and_distinct(tmp_path):
    assert sha256_bytes(b"abc") == sha256_bytes(b"abc")
    assert sha256_bytes(b"abc") != sha256_bytes(b"abd")

    left = pd.DataFrame({"a": [1, 2]})
    right = pd.DataFrame({"a": [1, 3]})
    assert sha256_dataframe(left) == sha256_dataframe(left.copy())
    assert sha256_dataframe(left) != sha256_dataframe(right)

    path = write_dataframe(left, tmp_path / "data.parquet")
    assert sha256_file(path) == sha256_file(path)


def test_dataframe_profile():
    frame = pd.DataFrame({"a": [1, None], "b": ["x", "y"]})
    profile = dataframe_profile(frame)
    assert profile["rows"] == 2
    assert profile["columns"] == 2
    assert profile["null_cells"] == 1
    assert profile["column_names"] == ["a", "b"]


def test_version_store_commits_and_loads(tmp_path):
    store = VersionStore(tmp_path / "store")
    frame = pd.DataFrame({"metric": [1.0, 2.0, 3.0]})
    manifest = store.commit(frame, "features", "processed", notes="first", seed=42)
    assert manifest.version.startswith("v001_")
    assert manifest.rows == 3

    loaded, meta = store.load("features")
    pd.testing.assert_frame_equal(loaded, frame)
    assert meta["notes"] == "first"
    assert meta["seed"] == 42

    second = store.commit(frame.assign(metric=[4.0, 5.0, 6.0]), "features", "processed", parents=[manifest.version])
    assert second.version.startswith("v002_")
    assert second.parents == [manifest.version]

    history = store.history("features")
    assert [record["version"] for record in history] == [manifest.version, second.version]
    assert store.latest("features")["version"] == second.version


def test_version_store_rejects_unknown_version(tmp_path):
    store = VersionStore(tmp_path / "store")
    store.commit(pd.DataFrame({"a": [1]}), "asset", "stage")
    with pytest.raises(FileNotFoundError):
        store.load("asset", version="v999_missing")


def test_manifest_index_is_json(tmp_path):
    store = VersionStore(tmp_path / "store")
    store.commit(pd.DataFrame({"a": [1]}), "asset", "stage")
    index = json.loads((tmp_path / "store" / "versions.json").read_text(encoding="utf-8"))
    assert isinstance(index, list) and len(index) == 1
    assert index[0]["asset"] == "asset"
