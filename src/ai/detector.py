"""Nạp model YOLO pretrained (YOLOv8 / YOLO11 / YOLO26) và chạy suy luận."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from src.ai.config import AIConfig
from src.ai.types import Detection

logger = logging.getLogger(__name__)


class VehicleDetector:
    """Bọc model YOLO (Ultralytics): load 1 lần, thread-safe, dùng chung cho mọi request."""

    def __init__(self, config: AIConfig, warmup: bool = True) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._model: Any = None
        self.load_time_s: float = 0.0
        self.load()
        if warmup:
            self.warmup()

    def load(self) -> None:
        from ultralytics import YOLO

        path = self.config.model_path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        logger.info(
            "Đang nạp model %s (%s) từ %s",
            self.config.model_version,
            self.config.model_name,
            path,
        )
        self._model = YOLO(path)
        self.load_time_s = time.perf_counter() - start
        logger.info("Nạp model xong sau %.2fs", self.load_time_s)

    def warmup(self) -> None:
        import numpy as np

        size = self.config.img_size
        self.infer(np.zeros((size, size, 3), dtype=np.uint8))

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def info(self) -> dict[str, Any]:
        path = Path(self.config.model_path)
        size_mb = path.stat().st_size / 1e6 if path.exists() else None
        n_params = None
        model_obj = getattr(self._model, "model", None)
        if model_obj is not None and hasattr(model_obj, "parameters"):
            n_params = sum(p.numel() for p in model_obj.parameters())
        return {
            "model_version": self.config.model_version,
            "model_name": self.config.model_name,
            "weights_size_mb": round(size_mb, 2) if size_mb else None,
            "parameters": n_params,
            "load_time_s": round(self.load_time_s, 3),
            "device": self.config.device,
        }

    def infer(self, frame: Any) -> Any:
        c = self.config
        with self._lock:
            results = self._model.predict(
                frame,
                conf=c.conf_threshold,
                iou=c.iou_threshold,
                imgsz=c.img_size,
                classes=c.vehicle_classes,
                device=c.device,
                verbose=False,
            )
        return results[0]

    def detect(self, frame: Any) -> list[Detection]:
        return boxes_to_detections(self.infer(frame).boxes, self.config.class_names)


def boxes_to_detections(boxes: Any, class_names: dict[int, str]) -> list[Detection]:
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    out: list[Detection] = []
    for box, c, k in zip(xyxy, conf, cls, strict=False):
        if int(k) not in class_names:
            continue
        out.append(Detection(tuple(map(float, box)), float(c), int(k), class_names[int(k)]))
    return out


def tracks_to_detections(tracks: Any, class_names: dict[int, str]) -> list[Detection]:
    out: list[Detection] = []
    if tracks is None or len(tracks) == 0:
        return out
    for row in tracks:
        k = int(row[6])
        if k not in class_names:
            continue
        out.append(
            Detection(
                bbox=(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                confidence=float(row[5]),
                class_id=k,
                class_name=class_names[k],
                track_id=int(row[4]),
            )
        )
    return out
