"""FastAPI application for validated threat prediction and explanations."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.schemas import PredictionRequest
from src.config import ARTIFACTS_DIR, DEFAULT_CORS_ORIGINS, METRICS_PATH
from src.model.inference import FeatureValidationError, ThreatDetector

logger = logging.getLogger("threatlens.api")


def _cors_origins() -> list[str]:
    value = os.getenv("THREATLENS_CORS_ORIGINS")
    if not value:
        return list(DEFAULT_CORS_ORIGINS)
    return [origin.strip() for origin in value.split(",") if origin.strip()]


def create_app(
    detector: ThreatDetector | Any | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    metrics_path: Path = METRICS_PATH,
) -> FastAPI:
    """Create the application; tests may inject a detector without disk access."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if detector is not None:
            app.state.detector = detector
        else:
            try:
                app.state.detector = ThreatDetector.load(artifacts_dir)
                logger.info(
                    json.dumps(
                        {
                            "event": "model_loaded",
                            "model_version": app.state.detector.model_version,
                        }
                    )
                )
            except Exception:
                app.state.detector = None
                logger.exception("ThreatLens model artifact loading failed")
        yield

    app = FastAPI(
        title="ThreatLens API",
        description="Explainable network-flow threat detection and triage.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.detector = detector
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        started = time.perf_counter()
        outcome = "ok"
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            if status_code >= 400:
                outcome = "error"
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception:
            outcome = "error"
            raise
        finally:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
            active_detector = getattr(request.app.state, "detector", None)
            log_record = {
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "latency_ms": elapsed_ms,
                "outcome": outcome,
                "model_version": getattr(active_detector, "model_version", None),
            }
            logger.info(json.dumps(log_record, separators=(",", ":")))

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(_request: Request, exc: RequestValidationError):
        errors = [
            {
                "loc": error.get("loc", ()),
                "msg": error.get("msg", "Invalid request."),
                "type": error.get("type", "value_error"),
            }
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(FeatureValidationError)
    async def feature_validation_handler(_request: Request, exc: FeatureValidationError):
        detail: dict[str, Any] = {"message": str(exc)}
        if exc.missing:
            detail["missing"] = exc.missing
        if exc.unexpected:
            detail["unexpected"] = exc.unexpected
        return JSONResponse(status_code=422, content={"detail": detail})

    def get_detector() -> ThreatDetector:
        active = getattr(app.state, "detector", None)
        if active is None:
            raise RuntimeError("model artifacts are not loaded")
        return active

    def validate_feature_names(active: ThreatDetector, features: dict[str, float]) -> None:
        required = set(active.feature_names)
        provided = set(features)
        missing = sorted(required - provided)
        unexpected = sorted(provided - required)
        if missing or unexpected:
            parts = []
            if missing:
                parts.append(f"missing required features: {missing}")
            if unexpected:
                parts.append(f"unexpected features: {unexpected}")
            raise FeatureValidationError("; ".join(parts), missing=missing, unexpected=unexpected)

    @app.get("/health")
    async def health():
        active = getattr(app.state, "detector", None)
        loaded = active is not None
        payload = {
            "status": "ok" if loaded else "unavailable",
            "model_loaded": loaded,
            "model_version": getattr(active, "model_version", None),
        }
        return JSONResponse(status_code=200 if loaded else 503, content=payload)

    @app.get("/model-info")
    async def model_info():
        active = get_detector()
        info = active.model_info()
        try:
            metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
            binary = metrics.get("binary_test", {})
            info["metrics_summary"] = {
                "recall": binary.get("recall"),
                "precision": binary.get("precision"),
                "macro_f1": binary.get("macro_f1"),
                "roc_auc": binary.get("roc_auc"),
            }
        except (OSError, json.JSONDecodeError):
            info["metrics_summary"] = None
        return info

    @app.post("/predict")
    async def predict(payload: PredictionRequest):
        try:
            active = get_detector()
            validate_feature_names(active, payload.features)
            return active.predict(payload.features)
        except FeatureValidationError:
            raise
        except Exception:
            logger.exception("Prediction failed")
            return JSONResponse(
                status_code=500,
                content={"detail": "Prediction failed; see server logs using the request ID."},
            )

    @app.post("/explain")
    async def explain(payload: PredictionRequest):
        try:
            active = get_detector()
            validate_feature_names(active, payload.features)
            return active.explain(payload.features)
        except FeatureValidationError:
            raise
        except Exception:
            logger.exception("Explanation failed")
            return JSONResponse(
                status_code=500,
                content={"detail": "Explanation failed; see server logs using the request ID."},
            )

    return app


app = create_app()
