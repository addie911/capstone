"""End-to-end orchestration for the platform.

Each stage is a pure function of configuration and upstream artefacts, so the
same code runs from the CLI, ``scripts/run_all.py`` and the tests. The only
stage that needs a running service is ingestion, which talks to the FastAPI
source over HTTP exactly as a scheduled job would.
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from aurora.api.client import WarehouseClient
from aurora.clean.cleaning import clean_tables, cleaning_summary
from aurora.config import ensure_directories, load_config, resolve_paths
from aurora.eda.report import generate_eda
from aurora.features import FeatureResult, build_features, feature_summary
from aurora.ingest.pipeline import IngestResult, ingest_snapshot, load_snapshot
from aurora.io import utc_now_iso, write_dataframe, write_json
from aurora.models import TrainResult, train
from aurora.quality.checks import QualityReport, run_quality_checks
from aurora.quality.contracts import data_dictionary
from aurora.quality.report import generate_quality_report
from aurora.synth import generate_warehouse, write_sample, write_source_export


def generate(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generate the source export, sample slice and metadata."""
    config = config or load_config()
    paths = ensure_directories(config)
    started = time.perf_counter()
    bundle = generate_warehouse(config)
    write_source_export(bundle, str(paths["data_raw"] / "source"))
    write_sample(bundle, str(paths["sample"]), n_students=int(config["data"]["sample_students"]))
    write_json(bundle.metadata, paths["metadata"] / "generation_manifest.json")
    write_json(bundle.defect_log, paths["metadata"] / "defect_log.json")
    write_json(data_dictionary(), paths["metadata"] / "data_dictionary.json")
    return {
        "rows": bundle.summary(),
        "defects": len(bundle.defect_log),
        "duration_seconds": round(time.perf_counter() - started, 2),
        "source": str(paths["data_raw"] / "source" / str(config["api"]["snapshot_version"])),
        "metadata": bundle.metadata,
    }


def _wait_for_api(base_url: str, timeout: float = 40.0) -> None:
    deadline = time.perf_counter() + timeout
    last_error: Exception | None = None
    while time.perf_counter() < deadline:
        try:
            response = requests.get(f"{base_url}/health", timeout=2)
            if response.status_code == 200:
                return
        except Exception as exc:  # noqa: BLE001 - retry any connection error
            last_error = exc
        time.sleep(0.4)
    raise RuntimeError(f"Source API did not become ready at {base_url}: {last_error}")


class _ApiServer:
    """Context manager that runs uvicorn in a child process."""

    def __init__(self, config: dict[str, Any]):
        self.host = str(config["api"]["host"])
        self.port = int(config["api"]["port"])
        self.base_url = f"http://{self.host}:{self.port}"
        self.process: subprocess.Popen | None = None

    def __enter__(self) -> "_ApiServer":
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "aurora.api.app:app",
                "--host",
                self.host,
                "--port",
                str(self.port),
                "--log-level",
                "warning",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _wait_for_api(self.base_url)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self.process.kill()


def start_api(config: dict[str, Any] | None = None) -> _ApiServer:
    return _ApiServer(config or load_config())


def ingest(config: dict[str, Any] | None = None, *, client: WarehouseClient | None = None) -> IngestResult:
    config = config or load_config()
    return ingest_snapshot(config, client=client)


def ingest_over_http(config: dict[str, Any] | None = None) -> IngestResult:
    """Start the source API, pull every table over HTTP, then stop the API."""
    config = config or load_config()
    with _ApiServer(config) as server:
        client = WarehouseClient(
            base_url=server.base_url,
            api_key=str(config["api"]["api_key"]),
            page_size=int(config["api"]["page_size"]),
            timeout=float(config["api"]["timeout_seconds"]),
            max_retries=int(config["api"]["max_retries"]),
        )
        return ingest_snapshot(config, client=client)


@dataclass
class QualityOutcome:
    raw: QualityReport
    post: QualityReport
    clean_tables: dict[str, pd.DataFrame]
    cleaning_summary: pd.DataFrame
    quarantine_rows: int
    paths: dict[str, str] = field(default_factory=dict)


def quality_and_clean(
    tables: dict[str, pd.DataFrame],
    config: dict[str, Any],
    *,
    reports_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
) -> QualityOutcome:
    paths = resolve_paths(config)
    reports = Path(reports_dir) if reports_dir else paths["reports"]
    figures = Path(figures_dir) if figures_dir else paths["figures"]
    snapshot = str(config["data"]["snapshot_date"])

    raw_report = run_quality_checks(tables, snapshot_date=snapshot)
    raw_paths = generate_quality_report(raw_report, figures_dir=figures, reports_dir=reports, label="raw")

    cleaned = clean_tables(tables, config)
    for table, frame in cleaned.tables.items():
        write_dataframe(frame, paths["data_clean"] / f"{table}.parquet")
    for table, frame in cleaned.quarantine.items():
        write_dataframe(frame, paths["data_quarantine"] / f"{table}.csv", fmt="csv")

    summary = cleaning_summary(cleaned)
    write_json(cleaned.to_dict(), paths["metadata"] / "cleaning_log.json")
    write_dataframe(summary, reports / "cleaning_actions.csv", fmt="csv")

    post_report = run_quality_checks(
        cleaned.tables,
        snapshot_date=snapshot,
        allow_extra_columns=True,
        relaxed_nulls=True,
    )
    post_paths = generate_quality_report(
        post_report, figures_dir=figures, reports_dir=reports, label="clean"
    )
    write_json(
        {
            "raw": raw_report.to_dict(),
            "clean": post_report.to_dict(),
        },
        paths["metadata"] / "quality_summary.json",
    )
    return QualityOutcome(
        raw=raw_report,
        post=post_report,
        clean_tables=cleaned.tables,
        cleaning_summary=summary,
        quarantine_rows=cleaned.quarantine_rows,
        paths={**raw_paths, **{f"clean_{k}": v for k, v in post_paths.items()}},
    )


def run_eda(tables: dict[str, pd.DataFrame], config: dict[str, Any]) -> dict[str, Any]:
    return generate_eda(
        tables,
        config,
        figures_dir=resolve_paths(config)["figures"],
        reports_dir=resolve_paths(config)["reports"],
    )


def build_and_save_features(
    tables: dict[str, pd.DataFrame], config: dict[str, Any]
) -> FeatureResult:
    paths = resolve_paths(config)
    result = build_features(tables, config)
    write_dataframe(result.frame, paths["ml_ready"] / "features.parquet")
    write_dataframe(result.frame.head(500), paths["sample"] / "features_sample.csv", fmt="csv")
    write_json(result.to_manifest(), paths["metadata"] / "feature_contract.json")
    write_dataframe(feature_summary(result), paths["reports"] / "feature_summary.csv", fmt="csv")
    return result


def run_all(
    config: dict[str, Any] | None = None,
    *,
    fast: bool = False,
    track: bool = True,
    skip_generate: bool = False,
) -> dict[str, Any]:
    """Run generation, ingestion, quality, EDA, features and training."""
    config = config or load_config()
    ensure_directories(config)
    timeline: dict[str, Any] = {"started_at": utc_now_iso(), "stages": {}}

    if not skip_generate:
        t0 = time.perf_counter()
        timeline["stages"]["generate"] = generate(config)
        timeline["stages"]["generate"]["seconds"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    result = ingest_over_http(config)
    timeline["stages"]["ingest"] = {
        "snapshot_id": result.snapshot_id,
        "rows": result.row_counts,
        "seconds": round(time.perf_counter() - t0, 2),
        "api": result.manifest.get("api"),
    }

    t0 = time.perf_counter()
    tables, manifest = load_snapshot(config)
    quality = quality_and_clean(tables, config)
    timeline["stages"]["quality"] = {
        "raw_score": quality.raw.score,
        "clean_score": quality.post.score,
        "quarantine_rows": quality.quarantine_rows,
        "seconds": round(time.perf_counter() - t0, 2),
    }

    t0 = time.perf_counter()
    eda = run_eda(quality.clean_tables, config)
    timeline["stages"]["eda"] = {
        "report": eda["report"],
        "figures": len(eda["figures"]),
        "seconds": round(time.perf_counter() - t0, 2),
    }

    t0 = time.perf_counter()
    features = build_and_save_features(quality.clean_tables, config)
    timeline["stages"]["features"] = {
        "rows": int(len(features.frame)),
        "features": len(features.feature_columns),
        "positive_rate": features.meta["positive_rate"],
        "seconds": round(time.perf_counter() - t0, 2),
    }

    t0 = time.perf_counter()
    training = train(features, config, fast=fast, track=track)
    timeline["stages"]["train"] = {
        **training.summary(),
        "seconds": round(time.perf_counter() - t0, 2),
    }

    timeline["finished_at"] = utc_now_iso()
    timeline["snapshot"] = manifest.get("snapshot_id")
    write_json(timeline, resolve_paths(config)["reports"] / "run_timeline.json")
    return {
        "ingest": result,
        "quality": quality,
        "eda": eda,
        "features": features,
        "training": training,
        "timeline": timeline,
    }
