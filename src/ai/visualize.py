"""Vẽ khung xe, điểm anchor, vạch đếm ảo và bảng số liệu lên frame."""

from __future__ import annotations

import base64
from typing import Any

from src.ai.types import FrameResult

COLORS: dict[str, tuple[int, int, int]] = {
    "car": (0, 200, 0),
    "motorcycle": (255, 160, 0),
    "bus": (0, 140, 255),
    "truck": (200, 0, 200),
}
LINE_COLOR = (0, 0, 255)


def draw_result(frame: Any, result: FrameResult, copy: bool = True) -> Any:
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    img = frame.copy() if copy else frame
    crossed = {e.track_id for e in result.new_crossings}

    for det in result.detections:
        x1, y1, x2, y2 = map(int, det.bbox)
        color = COLORS.get(det.class_name, (255, 255, 255))
        thickness = 4 if det.track_id in crossed else 2
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        label = det.class_name if det.track_id is None else f"#{det.track_id} {det.class_name}"
        label += f" {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, font, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        ax, ay = map(int, det.anchor(result.anchor))
        cv2.circle(img, (ax, ay), 5, (0, 255, 255), -1)
        cv2.circle(img, (ax, ay), 5, (0, 0, 0), 1)

    if result.count_line_px:
        lx1, ly1, lx2, ly2 = result.count_line_px
        cv2.line(img, (lx1, ly1), (lx2, ly2), LINE_COLOR, 3 if not crossed else 5)

    _draw_panel(img, result, cv2, font)
    return img


def _draw_panel(img: Any, result: FrameResult, cv2: Any, font: int) -> None:
    lines = [f"Model: {result.model_version} ({result.model_name})"]
    if result.line_counts is not None:
        lc = result.line_counts
        lines.append(
            f"Counted: {lc.total}  (in {lc.by_direction['in']} / out {lc.by_direction['out']})"
        )
        lines.extend(f"  {k}: {v}" for k, v in sorted(lc.by_class.items()))
    else:
        lines.append(f"In frame: {result.num_detections}")
    lines.append(f"Latency: {result.timings_ms.get('total', 0):.0f} ms")

    h = 22 * len(lines) + 10
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (330, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (8, 24 + 22 * i), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def encode_jpeg_base64(img: Any, quality: int = 80) -> str:
    import cv2

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Không encode được ảnh")
    return base64.b64encode(buf.tobytes()).decode("ascii")
