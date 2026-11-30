"""HTTP client for the Northfield warehouse API.

Handles pagination, authentication, retries with exponential backoff and clear
error messages, so the ingestion step behaves like a production job rather than
a notebook cell.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class WarehouseAPIError(RuntimeError):
    """Raised when the source API cannot be read after retries."""


@dataclass
class ClientStats:
    requests: int = 0
    pages: int = 0
    retries: int = 0
    duration_seconds: float = 0.0
    per_table: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "pages": self.pages,
            "duration_seconds": round(self.duration_seconds, 3),
            "rows_per_table": dict(self.per_table),
        }


class WarehouseClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        page_size: int = 1000,
        timeout: float = 30.0,
        max_retries: int = 3,
        session: requests.Session | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.page_size = int(page_size)
        self.timeout = float(timeout)
        self.stats = ClientStats()
        self.session = session or requests.Session()
        retry = Retry(
            total=max_retries,
            read=max_retries,
            connect=max_retries,
            backoff_factor=0.4,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET", "POST"}),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        self.session.headers.update({"X-API-Key": api_key, "Accept": "application/json"})

    # -- primitives -------------------------------------------------------
    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        started = time.perf_counter()
        response = self.session.get(url, params=params, timeout=self.timeout)
        self.stats.requests += 1
        self.stats.duration_seconds += time.perf_counter() - started
        if response.status_code == 401:
            raise WarehouseAPIError("Authentication failed: check AURORA_API_KEY / api.api_key")
        if response.status_code == 404:
            raise WarehouseAPIError(f"Not found: {path}")
        if response.status_code >= 400:
            raise WarehouseAPIError(f"{response.status_code} for {url}: {response.text[:300]}")
        return response.json()

    # -- endpoints --------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def list_tables(self) -> list[dict[str, Any]]:
        payload = self._get("/v1/tables")
        return list(payload)

    def fetch_table(self, table: str, page_size: int | None = None) -> pd.DataFrame:
        size = int(page_size or self.page_size)
        frames: list[pd.DataFrame] = []
        offset = 0
        total: int | None = None
        while True:
            payload = self._get(f"/v1/tables/{table}", limit=size, offset=offset)
            total = int(payload["total"])
            rows = payload["rows"]
            self.stats.pages += 1
            if rows:
                frames.append(pd.DataFrame(rows))
            offset += len(rows)
            if not rows or offset >= total:
                break
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if total is not None and len(frame) != total:
            raise WarehouseAPIError(f"{table}: expected {total} rows, received {len(frame)}")
        self.stats.per_table[table] = int(len(frame))
        return frame

    def iter_tables(self, page_size: int | None = None) -> Iterator[tuple[str, pd.DataFrame]]:
        for info in self.list_tables():
            yield info["table"], self.fetch_table(info["table"], page_size=page_size)

    def score(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        url = f"{self.base_url}/v1/risk/score"
        response = self.session.post(url, json={"records": records}, timeout=self.timeout)
        if response.status_code >= 400:
            raise WarehouseAPIError(f"{response.status_code}: {response.text[:300]}")
        return response.json()
