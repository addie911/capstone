"""The dashboard pages must render without raising on the shipped artefacts."""

from __future__ import annotations

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = PROJECT_ROOT / "src" / "aurora" / "dashboard"
PAGES = sorted((DASHBOARD / "pages").glob("*.py"))
SCRIPTS = [DASHBOARD / "app.py", *PAGES]

pytestmark = pytest.mark.skipif(
    not (PROJECT_ROOT / "data" / "processed" / "ml_ready" / "features.parquet").exists(),
    reason="dashboard tests need a built feature table (run `aurora run-all`)",
)


@pytest.mark.parametrize("script", SCRIPTS, ids=[path.stem for path in SCRIPTS])
def test_page_renders(script):
    app = AppTest.from_file(str(script), default_timeout=120)
    app.run()
    assert not app.exception, [str(error.value) for error in app.exception]
    assert app.markdown or app.metric, f"{script.name} rendered nothing"


def test_executive_overview_shows_kpis():
    app = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=120)
    app.run()
    labels = {metric.label for metric in app.metric}
    assert "Students in term" in labels
    assert "PR-AUC (held-out)" in labels


def test_watchlist_has_a_table():
    script = DASHBOARD / "pages" / "2_Risk_Watchlist.py"
    app = AppTest.from_file(str(script), default_timeout=120)
    app.run()
    assert not app.exception
    assert app.dataframe, "watchlist table did not render"
