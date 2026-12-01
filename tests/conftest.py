"""Shared fixtures for the Northfield platform test suite.

The suite is self-contained: it regenerates a small warehouse in memory rather
than depending on committed artefacts, and redirects every output path into a
temporary directory so a test run can never overwrite the demo repository.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aurora.clean.cleaning import clean_tables
from aurora.config import load_config
from aurora.features import build_features
from aurora.synth import generate_warehouse


@pytest.fixture(scope="session")
def config() -> dict[str, Any]:
    """A small but structurally complete configuration."""
    settings = copy.deepcopy(load_config())
    settings["data"]["n_students"] = 240
    settings["data"]["sample_students"] = 80
    settings["model"]["capacity_per_term"] = 40
    return settings


@pytest.fixture(scope="session")
def bundle(config):
    return generate_warehouse(config)


@pytest.fixture(scope="session")
def raw_tables(bundle) -> dict[str, pd.DataFrame]:
    return bundle.all_tables


@pytest.fixture(scope="session")
def cleaned(raw_tables, config):
    return clean_tables(raw_tables, config)


@pytest.fixture(scope="session")
def features(cleaned, config):
    return build_features(cleaned.tables, config)


@pytest.fixture(scope="session")
def sandbox(tmp_path_factory) -> dict[str, Any]:
    """A configuration whose every output path lives in a temp directory."""
    settings = copy.deepcopy(load_config())
    settings["data"]["n_students"] = 240
    settings["model"]["capacity_per_term"] = 40
    root = tmp_path_factory.mktemp("northfield")
    settings["paths"] = {
        "data_raw": str(root / "data" / "raw"),
        "data_interim": str(root / "data" / "interim"),
        "data_clean": str(root / "data" / "processed" / "clean"),
        "data_quarantine": str(root / "data" / "processed" / "quarantine"),
        "feature_store": str(root / "data" / "processed" / "feature_store"),
        "ml_ready": str(root / "data" / "processed" / "ml_ready"),
        "sample": str(root / "data" / "sample"),
        "metadata": str(root / "data" / "metadata"),
        "artifacts": str(root / "artifacts"),
        "models": str(root / "artifacts" / "models"),
        "reports": str(root / "artifacts" / "reports"),
        "figures": str(root / "artifacts" / "figures"),
        "mlruns": str(root / "artifacts" / "mlruns"),
        "logs": str(root / "artifacts" / "logs"),
    }
    return settings


@pytest.fixture(scope="session")
def trained(features, sandbox):
    from aurora.models import train

    return train(features, sandbox, track=False, fast=True)


@pytest.fixture(scope="session")
def source_export(bundle, tmp_path_factory) -> Path:
    """A stand-alone source export served by the API in tests."""
    from aurora.synth import write_source_export

    root = tmp_path_factory.mktemp("source")
    write_source_export(bundle, str(root))
    return root
