"""Configuration loading with environment overrides.

Precedence (highest first):
  1. explicit keyword overrides passed to :func:`load_config`
  2. environment variables (``AURORA_*``)
  3. ``config/config.yaml``
  4. built-in defaults defined in ``DEFAULTS``

The module deliberately keeps configuration as plain nested dictionaries so it
can be dumped into a run manifest, logged to MLflow and compared across runs.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

DEFAULTS: dict[str, Any] = {
    "project": {
        "name": "northfield-student-success",
        "institution": "Northfield University",
        "office": "Office of Student Success",
        "version": "1.0.0",
        "seed": 42,
    },
    "paths": {
        "data_raw": "data/raw",
        "data_interim": "data/interim",
        "data_clean": "data/processed/clean",
        "data_quarantine": "data/processed/quarantine",
        "feature_store": "data/processed/feature_store",
        "ml_ready": "data/processed/ml_ready",
        "sample": "data/sample",
        "metadata": "data/metadata",
        "artifacts": "artifacts",
        "models": "artifacts/models",
        "reports": "artifacts/reports",
        "figures": "artifacts/figures",
        "mlruns": "artifacts/mlruns",
        "logs": "artifacts/logs",
    },
    "api": {
        "host": "127.0.0.1",
        "port": 8010,
        "base_url": "http://127.0.0.1:8010",
        "api_key": "northfield-demo-key",
        "page_size": 1000,
        "timeout_seconds": 30,
        "max_retries": 3,
        "snapshot_version": "v1",
    },
    "data": {
        "n_students": 3000,
        "terms": ["2024-Fall", "2025-Spring", "2025-Fall", "2026-Spring"],
        "courses_per_student": [3, 4],
        "census_week": 6,
        "term_weeks": 14,
        "defect_profile": "realistic",
        "sample_students": 300,
        "snapshot_date": "2026-04-10",
    },
    "model": {
        "target": "at_risk",
        "test_term": "2026-Spring",
        "validation_term": "2025-Fall",
        "cv_folds": 5,
        "capacity_per_term": 300,
        "random_state": 42,
        "intervention_cost": 250,
        "tuition_per_term": 4200,
        "threshold_grid": [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
    },
    "dashboard": {
        "title": "Northfield University - Student Success",
        "page_icon": "🎓",
        "default_term": "2026-Spring",
        "refresh_seconds": 0,
    },
}

# environment variable -> (section, key, caster)
_ENV_OVERRIDES: dict[str, tuple[str, str, Any]] = {
    "AURORA_SEED": ("project", "seed", int),
    "AURORA_API_KEY": ("api", "api_key", str),
    "AURORA_API_PORT": ("api", "port", int),
    "AURORA_API_BASE_URL": ("api", "base_url", str),
    "AURORA_N_STUDENTS": ("data", "n_students", int),
    "AURORA_SNAPSHOT_DATE": ("data", "snapshot_date", str),
    "AURORA_TEST_TERM": ("model", "test_term", str),
    "AURORA_CAPACITY": ("model", "capacity_per_term", int),
    "AURORA_MLFLOW_TRACKING_URI": ("paths", "mlruns", str),
}


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``update`` into ``base`` without mutating either."""
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return loaded


def _apply_env(config: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(config)
    for env_name, (section, key, caster) in _ENV_OVERRIDES.items():
        raw = os.environ.get(env_name)
        if raw is None:
            continue
        try:
            out[section][key] = caster(raw)
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
            raise ValueError(f"Invalid value for {env_name}: {raw!r}") from exc
    return out


def load_config(path: str | Path | None = None, **overrides: Any) -> dict[str, Any]:
    """Load configuration from YAML, apply env overrides and keyword overrides.

    Parameters
    ----------
    path:
        Optional alternate YAML file. Defaults to ``config/config.yaml``.
    overrides:
        Nested dictionaries merged last, e.g. ``load_config(data={"n_students": 50})``.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    merged = _deep_merge(DEFAULTS, _read_yaml(config_path))
    merged = _apply_env(merged)
    if overrides:
        merged = _deep_merge(merged, overrides)
    return merged


def resolve_paths(config: dict[str, Any]) -> dict[str, Path]:
    """Resolve every configured path to an absolute :class:`Path`."""
    resolved: dict[str, Path] = {}
    for key, value in config["paths"].items():
        candidate = Path(value)
        resolved[key] = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    return resolved


def ensure_directories(config: dict[str, Any]) -> dict[str, Path]:
    """Create every configured directory and return the resolved paths."""
    paths = resolve_paths(config)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    # Additional derived directories used by the platform.
    for extra in ("processed", "models", "reports", "figures"):
        (paths["artifacts"] / extra).mkdir(parents=True, exist_ok=True)
    return paths


def as_flat_dict(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested config into ``section.key`` pairs (used for MLflow)."""
    flat: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(as_flat_dict(value, prefix=f"{name}."))
        elif isinstance(value, (list, tuple)):
            flat[name] = ",".join(str(item) for item in value)
        else:
            flat[name] = value
    return flat
