"""Prometheus metrics definitions for the Vehicle Counting API."""

from prometheus_client import Counter, Gauge, Histogram

MODEL_INFO = Gauge(
    "vehicle_api_model_info",
    "Static info about the running model version and backend",
    ["model_version", "backend"],
)

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests handled by the API (excluding /metrics)",
    ["method", "endpoint", "status", "model_version"],
)

INFERENCE_REQUESTS_TOTAL = Counter(
    "inference_requests_total",
    "Total vehicle counting inference requests",
    ["status", "model_version"],
)

INFERENCE_ERRORS_TOTAL = Counter(
    "inference_errors_total",
    "Total failed inference requests",
    ["reason", "model_version"],
)

INFERENCE_LATENCY_SECONDS = Histogram(
    "inference_latency_seconds",
    "Latency of vehicle counting inference requests in seconds",
    ["model_version"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

INFERENCE_FPS = Gauge(
    "inference_fps",
    "Processing speed (frames per second) of the latest counting run",
    ["model_version"],
)

VEHICLES_COUNTED_TOTAL = Counter(
    "vehicles_counted_total",
    "Cumulative number of vehicles counted across the virtual line",
    ["vehicle_class", "line_id", "model_version"],
)