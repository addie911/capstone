"""MLflow experiment tracking with a graceful local-only fallback.

The project must be gradeable offline, so tracking is best-effort: every run
also writes ``artifacts/reports/metrics.json`` and ``runs_summary.csv``. If the
MLflow server or filesystem store is unavailable, training continues.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


class ExperimentTracker:
    def __init__(self, tracking_uri: str | Path, experiment: str, *, enabled: bool = True):
        self.tracking_uri = str(tracking_uri)
        self.experiment = experiment
        self.enabled = enabled
        self.run_id: str | None = None
        self._mlflow: Any = None
        self._run: Any = None
        self.error: str | None = None

    def __enter__(self) -> "ExperimentTracker":
        if not self.enabled:
            return self
        try:
            import mlflow

            self._mlflow = mlflow
            Path(self.tracking_uri).mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment)
            self._run = mlflow.start_run(run_name="northfield-risk-training")
            self.run_id = self._run.info.run_id
        except Exception as exc:  # pragma: no cover - depends on local install
            self.error = str(exc)[:300]
            self.enabled = False
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._mlflow is not None and self._run is not None:
            try:
                self._mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
            except Exception:  # pragma: no cover
                pass

    # -- logging ----------------------------------------------------------
    def log_params(self, params: dict[str, Any]) -> None:
        if not self.enabled or self._mlflow is None:
            return
        clean = {str(key): _scalar(value) for key, value in params.items()}
        self._mlflow.log_params(clean)

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        flat = {
            str(key): float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if flat:
            self._mlflow.log_metrics(flat, step=step)

    def log_dict(self, payload: dict[str, Any], artifact_file: str) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.log_dict(payload, artifact_file)
        except Exception:  # pragma: no cover
            pass

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            if artifact_path:
                self._mlflow.log_artifact(str(path), artifact_path=artifact_path)
            else:
                self._mlflow.log_artifact(str(path))
        except Exception:  # pragma: no cover
            pass

    def log_model(self, pipeline: Any, *, name: str = "model") -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            import mlflow.sklearn

            mlflow.sklearn.log_model(pipeline, name=name)
        except Exception:  # pragma: no cover - custom estimator may not be supported
            pass

    def set_tags(self, tags: dict[str, str]) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.set_tags({str(k): str(v) for k, v in tags.items()})
        except Exception:  # pragma: no cover
            pass


def _scalar(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    if isinstance(value, (dict,)):
        return str(value)
    return value
