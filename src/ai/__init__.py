"""Core AI module: YOLO pretrained detection, ByteTrack tracking & virtual line counting."""

from src.ai.config import AIConfig, load_counting_line_yaml
from src.ai.line_counter import LineCounter
from src.ai.types import CrossingEvent, Detection, FrameResult, LineCounts

__all__ = [
    "AIConfig",
    "CrossingEvent",
    "Detection",
    "FrameResult",
    "LineCounter",
    "LineCounts",
    "load_counting_line_yaml",
]
