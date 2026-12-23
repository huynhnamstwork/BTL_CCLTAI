"""Cài đặt `BaseVehicleCounter` dùng YOLO pretrained + ByteTrack + LineCounter.

Gắn trực tiếp vào `src/app/counter.py` (kích hoạt khi `USE_MOCK_MODEL=false`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from src.ai.config import REPO_ROOT, AIConfig
from src.ai.pipeline import CountingPipeline
from src.app.counter import DEFAULT_CLASSES, BaseVehicleCounter, CountResult

FrameIterator = Callable[[str, int, int], tuple[int, Iterator[Any]]]


def _open_video_frames(source: str, max_frames: int, stride: int) -> tuple[int, Iterator[Any]]:
    import cv2

    is_stream = source.startswith(("rtsp://", "rtmp://", "http://", "https://"))
    resolved = source
    if not is_stream:
        p = Path(source)
        if not p.is_file():
            alt = REPO_ROOT / p
            if alt.is_file():
                resolved = str(alt)
            else:
                raise FileNotFoundError(f"Không tìm thấy nguồn video: {source}")

    cap = cv2.VideoCapture(resolved)
    if not cap.isOpened():
        raise ValueError(f"Không mở được nguồn video/camera: {source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    eff_fps = max(1, round(src_fps / max(1, stride)))

    def _gen() -> Iterator[Any]:
        read_idx = 0
        yielded = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                read_idx += 1
                if (read_idx - 1) % max(1, stride) != 0:
                    continue
                yield frame
                yielded += 1
                if max_frames > 0 and yielded >= max_frames:
                    break
        finally:
            cap.release()

    return eff_fps, _gen()


class YOLOVehicleCounter(BaseVehicleCounter):
    """Bộ đếm xe thật bằng YOLO pretrained + ByteTrack, tương thích 100% với FastAPI backend."""

    def __init__(
        self,
        model_version: str = "v1",
        model_path: str = "",
        config: AIConfig | None = None,
        pipeline: CountingPipeline | None = None,
        frame_reader: FrameIterator | None = None,
    ) -> None:
        self.config = config or AIConfig.from_env(
            model_version=model_version,
            model_path=model_path or None,
        )
        super().__init__(
            model_version=self.config.model_version,
            model_path=self.config.model_path,
        )
        self._pipeline = pipeline
        self._frame_reader = frame_reader or _open_video_frames

    @property
    def backend_name(self) -> str:
        return f"yolo-bytetrack ({self.config.model_name})"

    def _get_pipeline(self) -> CountingPipeline:
        if self._pipeline is None:
            self._pipeline = CountingPipeline(self.config)
        return self._pipeline

    def count(
        self,
        source: str,
        line_id: str = "line_1",
        classes: list[str] | None = None,
        mock_frames: int = 30,
    ) -> CountResult:
        """Chạy đếm xe trên video/stream và trả về `CountResult` chuẩn cho FastAPI."""
        target_classes = list(classes) if classes else list(DEFAULT_CLASSES)
        is_live_stream = source.startswith(("rtsp://", "rtmp://", "http://", "https://"))
        max_frames = self.config.max_frames
        if max_frames <= 0 and is_live_stream:
            max_frames = max(1, mock_frames)

        pipeline = self._get_pipeline()
        line = self.config.get_line(line_id)
        stream_key = f"{source}::{line_id}::{time.monotonic_ns()}"

        start = time.perf_counter()
        fps_in, frames = self._frame_reader(source, max_frames, self.config.frame_stride)
        processed = 0
        last_result = None
        try:
            for frame in frames:
                last_result = pipeline.process(
                    frame,
                    stream_id=stream_key,
                    frame_rate=fps_in,
                    count_line=line,
                    line_id=line_id,
                )
                processed += 1
        finally:
            pipeline.reset(stream_key)

        elapsed_s = max(time.perf_counter() - start, 1e-6)
        raw_by_class = (
            last_result.line_counts.by_class
            if last_result is not None and last_result.line_counts is not None
            else {}
        )
        counts = {cls_name: int(raw_by_class.get(cls_name, 0)) for cls_name in target_classes}

        return CountResult(
            model_version=self.model_version,
            backend=self.backend_name,
            source=source,
            line_id=line_id,
            counts=counts,
            total=sum(counts.values()),
            fps=round(processed / elapsed_s, 2) if processed > 0 else 0.0,
            latency_ms=round(elapsed_s * 1000.0, 2),
        )
