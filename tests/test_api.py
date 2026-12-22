"""Integration tests for Vehicle Counting API, Prometheus /metrics, and fault injection."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from src.app.counter import MockVehicleCounter
from src.app.main import create_app


def _make_client(model_version: str = "v1") -> TestClient:
    app = create_app(counter=MockVehicleCounter(model_version=model_version))
    return TestClient(app)


def test_health_endpoint(monkeypatch) -> None:
    monkeypatch.setenv("INJECT_ERROR_RATE", "0")
    monkeypatch.setenv("INJECT_DELAY_MS", "0")
    client = _make_client("v1")

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_version"] == "v1"
    assert body["backend"] == "mock"
    assert body["inject_error_rate"] == 0.0
    assert body["inject_delay_ms"] == 0


def test_count_endpoint_returns_valid_counts(monkeypatch) -> None:
    monkeypatch.setenv("INJECT_ERROR_RATE", "0")
    monkeypatch.setenv("INJECT_DELAY_MS", "0")
    client = _make_client("v1")

    resp = client.post(
        "/count",
        json={
            "source": "data/sample.mp4",
            "line_id": "line_1",
            "classes": ["car", "motorcycle"],
            "mock_frames": 20,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "v1"
    assert body["line_id"] == "line_1"
    assert set(body["counts"].keys()) == {"car", "motorcycle"}
    assert body["total"] == sum(body["counts"].values())
    assert body["fps"] > 0
    assert body["latency_ms"] >= 0


def test_metrics_endpoint_exposes_prometheus_series(monkeypatch) -> None:
    monkeypatch.setenv("INJECT_ERROR_RATE", "0")
    monkeypatch.setenv("INJECT_DELAY_MS", "0")
    client = _make_client("v2")

    client.get("/health")
    client.post("/count", json={"source": "data/sample.mp4", "line_id": "line_1"})

    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers.get("content-type", "")
    text = resp.text
    assert "http_requests_total" in text
    assert "inference_requests_total" in text
    assert "inference_latency_seconds" in text
    assert "inference_fps" in text
    assert 'model_version="v2"' in text


def test_fault_injection_error_rate(monkeypatch) -> None:
    monkeypatch.setenv("INJECT_ERROR_RATE", "1.0")
    monkeypatch.setenv("INJECT_DELAY_MS", "0")
    client = _make_client("v2")

    resp = client.post("/count", json={"source": "data/sample.mp4"})
    assert resp.status_code == 500

    metrics_resp = client.get("/metrics")
    assert "inference_errors_total" in metrics_resp.text
    assert 'reason="injected_error"' in metrics_resp.text


def test_fault_injection_delay(monkeypatch) -> None:
    monkeypatch.setenv("INJECT_ERROR_RATE", "0")
    monkeypatch.setenv("INJECT_DELAY_MS", "120")
    client = _make_client("v2")

    start = time.perf_counter()
    resp = client.post("/count", json={"source": "data/sample.mp4", "mock_frames": 10})
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert resp.status_code == 200
    assert elapsed_ms >= 100.0
    assert resp.json()["latency_ms"] >= 100.0