"""Pipeline đếm xe hoàn chỉnh: Detect (YOLO) -> Track (ByteTrack) -> Count (LineCounter)."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from src.ai.config import AIConfig
from src.ai.detector import VehicleDetector, boxes_to_detections, tracks_to_detections
from src.ai.line_counter import LineCounter
from src.ai.stream import StreamManager
from src.ai.tracker import Tracker, create_tracker
from src.ai.types import Detection, FrameResult, LineCoords


class CountingPipeline:
    def __init__(
        self,
        config: AIConfig,
        detector: Any = None,
        tracker_factory: Callable[[int], Tracker] | None = None,
    ) -> None:
        self.config = config
        self.detector = detector if detector is not None else VehicleDetector(config)
        if tracker_factory is None:
            def _make_tracker(fps: int) -> Tracker:
                return create_tracker(config.tracker, fps)
            tracker_factory = _make_tracker
        self.streams = StreamManager(
            tracker_factory=tracker_factory,
            counter_factory=self._new_counter,
            max_streams=config.max_streams,
            ttl_seconds=config.stream_ttl_seconds,
        )

    def _new_counter(self) -> LineCounter:
        c = self.config
        return LineCounter(
            c.count_line,
            anchor=c.count_anchor,
            max_age_frames=c.track_max_age_frames,
            class_voting=c.class_voting,
        )

    def process(
        self,
        frame: Any,
        stream_id: str | None = None,
        frame_rate: int | None = None,
        count_line: LineCoords | None = None,
        line_id: str | None = None,
    ) -> FrameResult:
        if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
            raise ValueError("Frame phải là ảnh màu BGR dạng (H, W, 3)")

        t0 = time.perf_counter()
        result = self.detector.infer(frame)
        t1 = time.perf_counter()
        height, width = frame.shape[:2]
        names = self.config.class_names
        timings = {"inference": (t1 - t0) * 1000.0}

        if stream_id is None:
            detections = boxes_to_detections(result.boxes, names)
            timings["total"] = (time.perf_counter() - t0) * 1000.0
            return self._build(detections, (width, height), timings)

        session = self.streams.get(stream_id, frame_rate or self.config.default_frame_rate)
        with session.lock:
            boxes = result.boxes.cpu().numpy() if result.boxes is not None else None
            tracks = session.tracker.update(boxes, frame) if boxes is not None else []
            detections = tracks_to_detections(tracks, names)
            counter = session.counter
            if count_line is not None:
                counter.set_line(count_line)
            elif counter.frame_index == 0:
                lookup_key = line_id or stream_id
                if lookup_key in self.config.lines:
                    counter.set_line(self.config.lines[lookup_key])
            counter.set_frame_size(width, height)
            events = counter.update(detections)
            t2 = time.perf_counter()
            timings["tracking"] = (t2 - t1) * 1000.0
            timings["total"] = (t2 - t0) * 1000.0
            fr = self._build(detections, (width, height), timings)
            fr.stream_id = stream_id
            fr.frame_index = counter.frame_index
            fr.line_counts = counter.counts.copy()
            fr.new_crossings = events
            fr.count_line_px = counter.line_px
            fr.count_line = tuple(counter.line)
            return fr

    def _build(
        self,
        detections: list[Detection],
        size: tuple[int, int],
        timings: dict[str, float],
    ) -> FrameResult:
        counts = Counter(d.class_name for d in detections)
        return FrameResult(
            model_version=self.config.model_version,
            model_name=self.config.model_name,
            image_size=size,
            detections=detections,
            counts_in_frame={
                name: counts.get(name, 0) for name in self.config.class_names.values()
            },
            timings_ms=timings,
            anchor=self.config.count_anchor,
        )

    def reset(self, stream_id: str | None = None) -> int:
        return self.streams.reset(stream_id)
