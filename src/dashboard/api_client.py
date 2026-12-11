"""Small HTTP client for the local ThreatLens inference API."""

from __future__ import annotations

from typing import Any

import requests


class ApiError(RuntimeError):
    """A concise, user-safe API connectivity or response error."""


class ApiClient:
    """Call the prediction API without exposing server internals to the UI."""

    def __init__(self, base_url: str, timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        if not self.base_url:
            raise ValueError("base_url must not be empty")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")

    def _request(self, method: str, endpoint: str, payload: dict[str, Any] | None = None):
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        try:
            if method == "GET":
                response = requests.get(url, timeout=self.timeout)
            else:
                response = requests.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise ApiError(
                "ThreatLens API is unavailable. Check that the API service is running."
            ) from exc

        if not response.ok:
            raise ApiError(f"ThreatLens API is unavailable (HTTP {response.status_code}).")
        try:
            result = response.json()
        except ValueError as exc:
            raise ApiError("ThreatLens API returned an unreadable response.") from exc
        if not isinstance(result, dict):
            raise ApiError("ThreatLens API returned an unexpected response format.")
        return result

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        return self._request("POST", "/predict", {"features": features})

    def explain(self, features: dict[str, float]) -> dict[str, Any]:
        return self._request("POST", "/explain", {"features": features})
