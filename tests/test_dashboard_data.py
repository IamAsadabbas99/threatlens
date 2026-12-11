"""Headless dashboard data and API-client contract tests."""

from __future__ import annotations

import pandas as pd
import pytest
import requests

from src.dashboard.api_client import ApiClient, ApiError
from src.dashboard.data import DashboardDataError, filter_alerts, load_demo_flows, load_metrics


def test_filter_alerts_combines_family_severity_risk_and_port(tmp_path):
    frame = pd.DataFrame(
        [
            {
                "flow_id": "a",
                "attack_family": "DDoS",
                "severity": "high",
                "risk_score": 90.0,
                "Destination Port": 443,
            },
            {
                "flow_id": "b",
                "attack_family": "DDoS",
                "severity": "high",
                "risk_score": 79.9,
                "Destination Port": 443,
            },
            {
                "flow_id": "c",
                "attack_family": "PortScan",
                "severity": "high",
                "risk_score": 90.0,
                "Destination Port": 22,
            },
            {
                "flow_id": "d",
                "attack_family": "DDoS",
                "severity": "medium",
                "risk_score": 90.0,
                "Destination Port": 443,
            },
        ]
    )

    result = filter_alerts(
        frame,
        families=["DDoS", "PortScan"],
        severities=["high"],
        min_risk=80.0,
        destination_port=443,
    )

    assert result["flow_id"].tolist() == ["a"]
    assert frame["flow_id"].tolist() == ["a", "b", "c", "d"]


def test_filter_alerts_includes_risk_boundary_and_unknown_family_is_empty():
    frame = pd.DataFrame(
        [
            {
                "flow_id": "boundary",
                "attack_family": "DDoS",
                "severity": "low",
                "risk_score": 60.0,
                "Destination Port": 443,
            }
        ]
    )

    boundary = filter_alerts(
        frame, families=None, severities=None, min_risk=60.0, destination_port=None
    )
    unknown = filter_alerts(
        frame, families=["Unknown family"], severities=None, min_risk=0.0, destination_port=None
    )

    assert boundary["flow_id"].tolist() == ["boundary"]
    assert unknown.empty


def test_load_metrics_reports_missing_file_as_dashboard_error(tmp_path):
    with pytest.raises(DashboardDataError, match="metrics"):
        load_metrics(tmp_path / "missing.json")


def test_load_demo_flows_rejects_missing_required_columns(tmp_path):
    path = tmp_path / "invalid.parquet"
    pd.DataFrame({"flow_id": ["DEMO-0001"]}).to_parquet(path, index=False)

    with pytest.raises(DashboardDataError, match="required columns"):
        load_demo_flows(path)


def test_api_client_maps_http_failures_to_api_error(monkeypatch):
    class FailedResponse:
        status_code = 503
        ok = False
        text = "internal server response details"

        def raise_for_status(self):
            raise requests.HTTPError("503 service unavailable")

    def fake_post(url, *, json, timeout):
        assert url.endswith("/explain")
        assert timeout == 5.0
        return FailedResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    client = ApiClient("http://localhost:8000")

    with pytest.raises(ApiError, match="unavailable") as error:
        client.explain({"Flow Duration": 1.0})

    assert "internal server response details" not in str(error.value)
