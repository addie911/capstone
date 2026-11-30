"""Command-line interface for the Northfield student-success platform.

Examples
--------
    aurora generate
    aurora run-all --fast
    aurora serve --port 8010
    aurora train --no-track
    aurora dashboard
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from aurora.config import ensure_directories, load_config, resolve_paths


def _clean_tables(config: dict) -> dict[str, pd.DataFrame]:
    paths = resolve_paths(config)
    clean_dir = paths["data_clean"]
    files = sorted(clean_dir.glob("*.parquet")) if clean_dir.exists() else []
    if files:
        return {path.stem: pd.read_parquet(path) for path in files}
    from aurora.ingest import load_snapshot
    from aurora.pipeline import quality_and_clean

    tables, _ = load_snapshot(config)
    return quality_and_clean(tables, config).clean_tables


def _cmd_generate(args: argparse.Namespace) -> int:
    from aurora.pipeline import generate

    summary = generate(load_config())
    print(f"Generated {summary['rows']} rows with {summary['defects']} injected defects")
    print(f"Source export: {summary['source']}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from aurora.pipeline import ingest_over_http

    result = ingest_over_http(load_config())
    print(f"Snapshot {result.snapshot_id}: {result.row_counts}")
    return 0


def _cmd_quality(args: argparse.Namespace) -> int:
    from aurora.ingest import load_snapshot
    from aurora.pipeline import quality_and_clean

    config = load_config()
    tables, _ = load_snapshot(config)
    outcome = quality_and_clean(tables, config)
    print(f"Raw score      : {outcome.raw.score:.2f} ({outcome.raw.status_counts})")
    print(f"Clean score    : {outcome.post.score:.2f} ({outcome.post.status_counts})")
    print(f"Quarantined    : {outcome.quarantine_rows} rows")
    print(f"Raw report     : {outcome.paths['html']}")
    print(f"Clean report   : {outcome.paths['clean_html']}")
    return 0


def _cmd_eda(args: argparse.Namespace) -> int:
    from aurora.pipeline import run_eda

    config = load_config()
    result = run_eda(_clean_tables(config), config)
    print(f"EDA report: {result['report']}")
    print(f"Figures   : {len(result['figures'])}")
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    from aurora.pipeline import build_and_save_features

    config = load_config()
    result = build_and_save_features(_clean_tables(config), config)
    print(f"Features: {result.frame.shape[0]} rows x {len(result.feature_columns)} features")
    print(f"Positive rate: {result.meta['positive_rate']:.2%}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from aurora.features import build_features
    from aurora.models import train

    config = load_config()
    features = build_features(_clean_tables(config), config)
    result = train(features, config, fast=args.fast, track=not args.no_track)
    summary = result.summary()
    print(f"Model    : {summary['model_version']} ({summary['algorithm']})")
    print(f"PR-AUC   : {summary['pr_auc']:.4f}")
    print(f"ROC-AUC  : {summary['roc_auc']:.4f}")
    print(f"Threshold: {summary['threshold']:.2f}")
    print(f"Test     : precision {summary['precision']:.3f} / recall {summary['recall']:.3f}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    config = load_config()
    uvicorn.run(
        "aurora.api.app:app",
        host=args.host or config["api"]["host"],
        port=args.port or int(config["api"]["port"]),
        reload=args.reload,
        log_level="info",
    )
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    import subprocess

    app = Path(__file__).parent / "dashboard" / "app.py"
    command = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port)]
    return subprocess.call(command)


def _cmd_run_all(args: argparse.Namespace) -> int:
    from aurora.pipeline import run_all

    outcome = run_all(load_config(), fast=args.fast, track=not args.no_track, skip_generate=args.skip_generate)
    timeline = outcome["timeline"]["stages"]
    print("Pipeline complete")
    for stage, payload in timeline.items():
        print(f"  {stage:9} {payload}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aurora", description="Northfield student-success platform")
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("generate", help="Generate the deterministic source export")
    generate.set_defaults(func=_cmd_generate)

    ingest = sub.add_parser("ingest", help="Start the source API and pull a landing snapshot")
    ingest.set_defaults(func=_cmd_ingest)

    quality = sub.add_parser("quality", help="Score and clean the latest snapshot")
    quality.set_defaults(func=_cmd_quality)

    eda = sub.add_parser("eda", help="Generate the EDA profile, figures and report")
    eda.set_defaults(func=_cmd_eda)

    features = sub.add_parser("features", help="Build and persist the student-term feature table")
    features.set_defaults(func=_cmd_features)

    train_cmd = sub.add_parser("train", help="Train, select and register the risk model")
    train_cmd.add_argument("--fast", action="store_true", help="Use the small model configuration")
    train_cmd.add_argument("--no-track", action="store_true", help="Skip MLflow logging")
    train_cmd.set_defaults(func=_cmd_train)

    serve = sub.add_parser("serve", help="Run the FastAPI source/scoring service")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=_cmd_serve)

    dashboard = sub.add_parser("dashboard", help="Run the Streamlit dashboard")
    dashboard.add_argument("--port", type=int, default=8501)
    dashboard.set_defaults(func=_cmd_dashboard)

    run_all = sub.add_parser("run-all", help="Run every pipeline stage end to end")
    run_all.add_argument("--fast", action="store_true")
    run_all.add_argument("--no-track", action="store_true")
    run_all.add_argument("--skip-generate", action="store_true")
    run_all.set_defaults(func=_cmd_run_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config()
    ensure_directories(config)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
