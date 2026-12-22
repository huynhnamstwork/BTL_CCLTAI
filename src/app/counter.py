"""Vehicle counter interface and mock implementation.

The AI module (YOLO pretrained + DeepSORT) should implement `BaseVehicleCounter`
so `main.py` can swap out `MockVehicleCounter` without changing API or metrics.
"""

from __future__ import annotations

import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

DEFAULT_CLASSES = ("car", "motorcycle", "bus", "truck")


@dataclass
class CountResult:
    """Standardized output contract shared between AI, Backend, and Monitoring."""

    model_version: str
    backend: str
    source: str
    line_id: str
    counts: dict[str, int] = field(default_factory=dict)
    total: int = 0
    fps: float = 0.0
    latency_ms: float = 0.0


class BaseVehicleCounter(ABC):
    """Abstract interface that real YOLO + DeepSORT counters will implement."""

    def __init__(self, model_version: str, model_path: str = "") -> None:
        self.model_version = model_version
        self.model_path = model_path

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Short label identifying the active inference backend."""

    @abstractmethod
    def count(
        self,
        source: str,
        line_id: str = "line_1",
        classes: list[str] | None = None,
        mock_frames: int = 30,
    ) -> CountResult:
        """Run vehicle counting on a video/stream source and return aggregated counts."""


class MockVehicleCounter(BaseVehicleCounter):
    """Simulated counter for parallel Backend, Monitoring, and Canary development."""

    @property
    def backend_name(self) -> str:
        return "mock"

    def count(
        self,
        source: str,
        line_id: str = "line_1",
        classes: list[str] | None = None,
        mock_frames: int = 30,
    ) -> CountResult:
        start = time.perf_counter()
        target_classes = classes or list(DEFAULT_CLASSES)

        # Simulate light compute latency proportional to requested frames
        simulated_sleep_s = max(0.01, min(0.25, mock_frames * 0.001))
        time.sleep(simulated_sleep_s)

        counts: dict[str, int] = {}
        for cls in target_classes:
            base = 8 if cls in ("car", "motorcycle") else 2
            counts[cls] = random.randint(0, base)

        elapsed_s = max(time.perf_counter() - start, 1e-6)
        fps = round(mock_frames / elapsed_s, 2)

        return CountResult(
            model_version=self.model_version,
            backend=self.backend_name,
            source=source,
            line_id=line_id,
            counts=counts,
            total=sum(counts.values()),
            fps=fps,
            latency_ms=round(elapsed_s * 1000.0, 2),
        )


def get_counter(
    model_version: str | None = None,
    model_path: str | None = None,
    use_mock: bool | None = None,
) -> BaseVehicleCounter:
    """Factory that returns the configured counter backend."""
    version = model_version or os.getenv("MODEL_VERSION", "v1")
    path = model_path if model_path is not None else os.getenv("MODEL_PATH", "")
    mock_flag = (
        use_mock
        if use_mock is not None
        else os.getenv("USE_MOCK_MODEL", "true").lower() in ("1", "true", "yes")
    )

    if mock_flag:
        return MockVehicleCounter(model_version=version, model_path=path)

    # Placeholder hook for Phase 1/6 integration (YOLO pretrained + DeepSORT)
    raise NotImplementedError(
        "Real YOLO + DeepSORT counter is not wired yet. "
        "Set USE_MOCK_MODEL=true or register the real counter in src/app/counter.py."
    )