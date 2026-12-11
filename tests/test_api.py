"""FastAPI endpoint, validation, logging, and CORS contract tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import create_app


class FakeDetector:
    feature_names = ["Flow Duration", "Destination Port"]
    model_version = "test-model"

    def predict(self, features):
        return {
            "label": "malicious",
            "probability": 0.91,
            "operating_threshold": 0.42,
            "risk_score": 91.0,
            "severity": "high",
            "attack_family": "DDoS",
            "attack_family_confidence": 0.88,
            "mitre": {
                "tactic": "Impact",
                "technique_id": "T1498",
                "technique_name": "Network Denial of Service",
                "url": "https://attack.mitre.org/techniques/T1498/",
            },
        }

    def explain(self, features):
        return {
            **self.predict(features),
            "output_space": "log_odds",
            "base_value": -1.0,
            "contributions": [
                {
                    "feature": "Flow Duration",
                    "value": 10.0,
                    "shap_value": 0.7,
                    "direction": "increases",
                }
            ],
        }

    def model_info(self):
        return {
            "model_version": self.model_version,
            "feature_count": 2,
            "operating_threshold": 0.42,
            "attack_families": ["BENIGN", "DDoS"],
            "training_dataset": "synthetic-test",
        }


def _client():
    return TestClient(create_app(FakeDetector()))


def test_health_endpoint_reports_loaded_model():
    response = _client().get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True
    assert response.json()["model_version"] == "test-model"


def test_model_info_endpoint_returns_summary():
    response = _client().get("/model-info")

    assert response.status_code == 200
    assert response.json()["feature_count"] == 2
    assert response.json()["operating_threshold"] == 0.42


def test_predict_endpoint_returns_contract():
    response = _client().post(
        "/predict",
        json={"features": {"Flow Duration": 10.0, "Destination Port": 443}},
    )

    assert response.status_code == 200
    assert response.json()["label"] == "malicious"
    assert response.json()["risk_score"] == 91.0
    assert response.json()["mitre"]["technique_id"] == "T1498"


def test_explain_endpoint_uses_log_odds_copy():
    response = _client().post(
        "/explain",
        json={"features": {"Flow Duration": 10.0, "Destination Port": 443}},
    )

    assert response.status_code == 200
    assert response.json()["output_space"] == "log_odds"
    assert response.json()["contributions"][0]["feature"] == "Flow Duration"


def test_invalid_feature_maps_to_safe_422():
    response = _client().post("/predict", json={"features": {"Flow Duration": 1.0}})

    assert response.status_code == 422
    assert "missing" in response.json()["detail"]["message"].lower()
    assert response.json()["detail"]["missing"] == ["Destination Port"]
    assert "traceback" not in response.text.lower()


def test_extra_nonfinite_and_oversized_requests_return_422():
    client = _client()
    extra = client.post(
        "/predict",
        json={"features": {"Flow Duration": 1.0, "Destination Port": 443, "unexpected": 1.0}},
    )
    oversized = client.post("/predict", json={"features": {f"f{i}": 1.0 for i in range(201)}})
    nonfinite = client.post(
        "/predict",
        content='{"features":{"Flow Duration":NaN,"Destination Port":443}}',
        headers={"content-type": "application/json"},
    )

    assert extra.status_code == 422
    assert oversized.status_code == 422
    assert nonfinite.status_code == 422


def test_detector_failure_does_not_expose_exception_details():
    class BrokenDetector(FakeDetector):
        def predict(self, features):
            raise RuntimeError("sensitive internals")

    response = TestClient(create_app(BrokenDetector())).post(
        "/predict", json={"features": {"Flow Duration": 1.0, "Destination Port": 443}}
    )

    assert response.status_code == 500
    assert "sensitive internals" not in response.text


def test_cors_allows_configured_dashboard_origin_only():
    client = _client()
    allowed = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:8501",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    blocked = client.options(
        "/predict",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8501"
    assert "access-control-allow-origin" not in blocked.headers
