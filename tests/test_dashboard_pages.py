"""Streamlit pages render without uncaught runtime exceptions."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGE_PATHS = [
    "src/dashboard/pages/1_Alerts.py",
    "src/dashboard/pages/2_Flow_Inspector.py",
    "src/dashboard/pages/3_Model_Card.py",
]


@pytest.mark.parametrize("page_path", PAGE_PATHS)
def test_dashboard_page_renders_without_exceptions(page_path: str):
    app = AppTest.from_file(str(ROOT / page_path), default_timeout=30).run()

    assert not app.exception, [item.message for item in app.exception]
