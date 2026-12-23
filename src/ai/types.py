"""Kiểu dữ liệu dùng chung cho Core AI (thuần Python, không phụ thuộc YOLO/OpenCV)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2 (pixel)
LineCoords = tuple[float, float, float, float]  # x1, y1, x2, y2 (pixel hoặc chuẩn hoá 0..1)


@dataclass(slots=True)
class Detection:
    """Một phương tiện được phát hiện trong frame."""

    bbox: BBox
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None

    def anchor(self, mode: str = "bottom") -> tuple[float, float]:
        """Điểm đại diện để xét cắt vạch (mặc định: giữa cạnh dưới bbox ~ bánh xe)."""
        x1, y1, x2, y2 = self.bbox
        cx = (x1 + x2) / 2.0
        return (cx, y2) if mode == "bottom" else (cx, (y1 + y2) / 2.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(v, 1) for v in self.bbox],
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
            "track_id": self.track_id,
        }


@dataclass(slots=True)
class CrossingEvent:
    """Sự kiện một xe vừa cắt qua vạch đếm."""

    track_id: int
    class_name: str
    direction: str  # "in" | "out"
    frame_index: int


@dataclass
class LineCounts:
    """Bộ đếm tích luỹ cho một luồng video."""

    total: int = 0
    by_class: dict[str, int] = field(default_factory=dict)
    by_direction: dict[str, int] = field(default_factory=lambda: {"in": 0, "out": 0})

    def copy(self) -> LineCounts:
        return LineCounts(self.total, dict(self.by_class), dict(self.by_direction))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameResult:
    """Kết quả xử lý một frame."""

    model_version: str
    model_name: str
    image_size: tuple[int, int]  # (width, height)
    detections: list[Detection]
    counts_in_frame: dict[str, int]
    timings_ms: dict[str, float]
    stream_id: str | None = None
    frame_index: int | None = None
    line_counts: LineCounts | None = None
    new_crossings: list[CrossingEvent] = field(default_factory=list)
    count_line_px: tuple[int, int, int, int] | None = None
    count_line: LineCoords | None = None
    anchor: str = "bottom"

    @property
    def num_detections(self) -> int:
        return len(self.detections)

    @property
    def avg_confidence(self) -> float:
        if not self.detections:
            return 0.0
        return sum(d.confidence for d in self.detections) / len(self.detections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "model_name": self.model_name,
            "stream_id": self.stream_id,
            "frame_index": self.frame_index,
            "image_size": {"width": self.image_size[0], "height": self.image_size[1]},
            "num_detections": self.num_detections,
            "avg_confidence": round(self.avg_confidence, 4),
            "counts_in_frame": self.counts_in_frame,
            "line_counts": self.line_counts.to_dict() if self.line_counts else None,
            "new_crossings": [asdict(e) for e in self.new_crossings],
            "count_line_px": list(self.count_line_px) if self.count_line_px else None,
            "count_line": list(self.count_line) if self.count_line else None,
            "detections": [d.to_dict() for d in self.detections],
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
        }
