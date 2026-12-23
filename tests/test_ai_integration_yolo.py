"""Integration test với YOLO thật (tự bỏ qua trên CI khi chưa cài ultralytics/cv2)."""

from __future__ import annotations

import os

import pytest

from src.ai.config import AIConfig
from src.ai.pipeline import CountingPipeline

pytest.importorskip("ultralytics")
cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def test_real_yolo_detects_and_tracks_bus() -> None:
    from ultralytics.utils import ASSETS

    bus_img = cv2.imread(str(ASSETS / "bus.jpg"))
    assert bus_img is not None

    cfg = AIConfig.from_env(
        model_version="v2",
        model_name=os.getenv("TEST_MODEL", "yolo26n.pt"),
        count_line=(0.5, 0.0, 0.5, 1.0),
    )
    pipe = CountingPipeline(cfg)

    single = pipe.process(bus_img)
    assert single.counts_in_frame["bus"] >= 1

    h, w = bus_img.shape[:2]
    canvas = np.zeros((h, w * 2, 3), dtype=np.uint8)
    canvas[:, w // 2 : w // 2 + w] = bus_img
    last = None
    for x in range(w, -1, -max(1, w // 30)):
        last = pipe.process(np.ascontiguousarray(canvas[:, x : x + w]), stream_id="pan")
    assert last is not None and last.line_counts is not None
    assert last.line_counts.by_class.get("bus", 0) == 1
