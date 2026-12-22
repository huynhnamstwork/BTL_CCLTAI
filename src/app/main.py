"""FastAPI application for Vehicle Counting with Prometheus metrics & fault injection."""

from __future__ import annotations

import os
import random
import time
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from src.app.counter import DEFAULT_CLASSES, BaseVehicleCounter, get_counter
from src.app.metrics import (
    HTTP_REQUESTS_TOTAL,
    INFERENCE_ERRORS_TOTAL,
    INFERENCE_FPS,
    INFERENCE_LATENCY_SECONDS,
    INFERENCE_REQUESTS_TOTAL,
    MODEL_INFO,
    VEHICLES_COUNTED_TOTAL,
)


class CountRequest(BaseModel):
    """Payload for triggering vehicle counting on a video or camera source."""

    source: str = Field(
        default="data/sample.mp4",
        description="Video file path or RTSP camera URL",
    )
    line_id: str = Field(
        default="line_1",
        description="Virtual counting line identifier from YAML config",
    )
    classes: list[str] = Field(
        default_factory=lambda: list(DEFAULT_CLASSES),
        description="Vehicle classes to include in the count",
    )
    mock_frames: Annotated[int, Field(ge=1, le=1000)] = 30


class CountResponse(BaseModel):
    """Aggregated vehicle counting response returned by POST /count."""

    model_version: str
    backend: str
    source: str
    line_id: str
    counts: dict[str, int]
    total: int
    fps: float
    latency_ms: float


def _read_float_env(name: str, default: float = 0.0) -> float:
    raw = os.getenv(name, str(default))
    try:
        return max(0.0, float(raw))
    except ValueError:
        return default


def _read_int_env(name: str, default: int = 0) -> int:
    raw = os.getenv(name, str(default))
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def create_app(counter: BaseVehicleCounter | None = None) -> FastAPI:
    """Create and configure the FastAPI app instance."""
    model_version = os.getenv("MODEL_VERSION", "v1")
    active_counter = counter or get_counter(model_version=model_version)

    app = FastAPI(title="Vehicle Counting API", version=model_version)
    app.state.counter = active_counter
    app.state.model_version = active_counter.model_version

    MODEL_INFO.labels(
        model_version=active_counter.model_version,
        backend=active_counter.backend_name,
    ).set(1)

    @app.middleware("http")
    async def record_http_metrics(request: Request, call_next):
        response = await call_next(request)
        if request.url.path != "/metrics":
            HTTP_REQUESTS_TOTAL.labels(
                method=request.method,
                endpoint=request.url.path,
                status=str(response.status_code),
                model_version=app.state.model_version,
            ).inc()
        return response

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "model_version": app.state.model_version,
            "backend": app.state.counter.backend_name,
            "inject_error_rate": min(1.0, _read_float_env("INJECT_ERROR_RATE", 0.0)),
            "inject_delay_ms": _read_int_env("INJECT_DELAY_MS", 0),
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/count", response_model=CountResponse)
    def count_vehicles(payload: CountRequest) -> CountResponse:
        version = app.state.model_version
        start = time.perf_counter()

        # Fault injection knobs for Canary / Rollback demos (read live per request)
        delay_ms = _read_int_env("INJECT_DELAY_MS", 0)
        error_rate = min(1.0, _read_float_env("INJECT_ERROR_RATE", 0.0))

        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)

        if error_rate > 0.0 and random.random() < error_rate:
            INFERENCE_ERRORS_TOTAL.labels(reason="injected_error", model_version=version).inc()
            INFERENCE_REQUESTS_TOTAL.labels(status="error", model_version=version).inc()
            INFERENCE_LATENCY_SECONDS.labels(model_version=version).observe(
                time.perf_counter() - start
            )
            raise HTTPException(
                status_code=500,
                detail=f"Simulated inference error on model version {version}",
            )

        try:
            result = app.state.counter.count(
                source=payload.source,
                line_id=payload.line_id,
                classes=payload.classes,
                mock_frames=payload.mock_frames,
            )
        except Exception as exc:
            INFERENCE_ERRORS_TOTAL.labels(reason="runtime_error", model_version=version).inc()
            INFERENCE_REQUESTS_TOTAL.labels(status="error", model_version=version).inc()
            INFERENCE_LATENCY_SECONDS.labels(model_version=version).observe(
                time.perf_counter() - start
            )
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        total_latency_s = time.perf_counter() - start
        INFERENCE_REQUESTS_TOTAL.labels(status="success", model_version=version).inc()
        INFERENCE_LATENCY_SECONDS.labels(model_version=version).observe(total_latency_s)
        INFERENCE_FPS.labels(model_version=version).set(result.fps)

        for vehicle_class, count_value in result.counts.items():
            if count_value > 0:
                VEHICLES_COUNTED_TOTAL.labels(
                    vehicle_class=vehicle_class,
                    line_id=result.line_id,
                    model_version=version,
                ).inc(count_value)

        return CountResponse(
            model_version=result.model_version,
            backend=result.backend,
            source=result.source,
            line_id=result.line_id,
            counts=result.counts,
            total=result.total,
            fps=result.fps,
            latency_ms=round(total_latency_s * 1000.0, 2),
        )

    return app


app = create_app()