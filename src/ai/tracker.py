"""Khởi tạo bộ tracker (ByteTrack / BoT-SORT) độc lập cho từng luồng video."""

from __future__ import annotations

import inspect
from typing import Any, Protocol


class Tracker(Protocol):
    def update(self, results: Any, img: Any = None) -> Any: ...


def _load_tracker_cfg(tracker_file: str) -> Any:
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    path = check_yaml(tracker_file)
    try:
        from ultralytics.utils import YAML

        data = YAML.load(path)
    except ImportError:
        from ultralytics.utils import yaml_load

        data = yaml_load(path)
    return IterableSimpleNamespace(**data)


def create_tracker(tracker_file: str = "bytetrack.yaml", frame_rate: int = 30) -> Tracker:
    """Tạo tracker độc lập từ cấu hình có sẵn của Ultralytics (hỗ trợ cả 8.3 & 8.4+)."""
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker

    cfg = _load_tracker_cfg(tracker_file)
    registry = {"bytetrack": BYTETracker, "botsort": BOTSORT}
    if cfg.tracker_type not in registry:
        raise ValueError(f"Tracker không hỗ trợ: {cfg.tracker_type}")
    if cfg.tracker_type == "botsort" and getattr(cfg, "with_reid", False):
        raise ValueError("BoT-SORT với ReID chưa được hỗ trợ")

    cls = registry[cfg.tracker_type]
    if "frame_rate" in inspect.signature(cls.__init__).parameters:
        return cls(args=cfg, frame_rate=frame_rate)
    cfg.track_buffer = max(1, round(cfg.track_buffer * frame_rate / 30))
    return cls(cfg)
