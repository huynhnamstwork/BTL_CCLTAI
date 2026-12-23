"""Thuật toán đếm xe cắt qua vạch ảo (line crossing) kèm bỏ phiếu nhãn theo track_id.

Hỗ trợ cả vạch toạ độ chuẩn hoá [0..1] lẫn vạch toạ độ pixel (vd [100, 400] -> [900, 400]).
Module thuần Python (không cần YOLO/OpenCV) nên chạy unit test cực nhanh trên CI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.ai.config import is_normalized_line
from src.ai.types import CrossingEvent, Detection, LineCoords, LineCounts

Point = tuple[float, float]


def _cross(a: Point, b: Point, p: Point) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    d1 = _cross(q1, q2, p1)
    d2 = _cross(q1, q2, p2)
    d3 = _cross(p1, p2, q1)
    d4 = _cross(p1, p2, q2)
    return ((d1 > 0) != (d2 > 0) or d1 == 0 or d2 == 0) and (
        (d3 > 0) != (d4 > 0) or d3 == 0 or d4 == 0
    )


@dataclass(slots=True)
class _TrackState:
    last_point: Point
    last_side: int
    last_frame: int
    counted: bool = False
    class_scores: dict[int, list] = field(default_factory=dict)

    def vote(self, det: Detection) -> tuple[int, str]:
        entry = self.class_scores.setdefault(det.class_id, [0.0, det.class_name])
        entry[0] += det.confidence
        best_id = max(self.class_scores, key=lambda k: self.class_scores[k][0])
        return best_id, self.class_scores[best_id][1]


class LineCounter:
    """Bộ đếm xe qua vạch cho một luồng video."""

    def __init__(
        self,
        line: LineCoords,
        anchor: str = "bottom",
        max_age_frames: int = 90,
        class_voting: bool = True,
    ) -> None:
        self.line = line
        self.anchor = anchor
        self.max_age_frames = max_age_frames
        self.class_voting = class_voting
        self._frame_size: tuple[int, int] | None = None
        self._a: Point = (0.0, 0.0)
        self._b: Point = (0.0, 0.0)
        self._tracks: dict[int, _TrackState] = {}
        self.frame_index = 0
        self.counts = LineCounts()

    def set_frame_size(self, width: int, height: int) -> None:
        """Quy đổi vạch sang toạ độ pixel (giữ nguyên nếu vạch đã là toạ độ pixel)."""
        if self._frame_size == (width, height):
            return
        x1, y1, x2, y2 = self.line
        if is_normalized_line(self.line):
            self._a = (x1 * width, y1 * height)
            self._b = (x2 * width, y2 * height)
        else:
            self._a = (float(x1), float(y1))
            self._b = (float(x2), float(y2))
        self._frame_size = (width, height)

    def set_line(self, line: LineCoords) -> None:
        if tuple(line) == tuple(self.line):
            return
        self.line = tuple(line)
        size = self._frame_size
        self._frame_size = None
        if size is not None:
            self.set_frame_size(*size)
        self._tracks.clear()

    @property
    def line_px(self) -> tuple[int, int, int, int] | None:
        if self._frame_size is None:
            return None
        return (int(self._a[0]), int(self._a[1]), int(self._b[0]), int(self._b[1]))

    def _side(self, p: Point) -> int:
        c = _cross(self._a, self._b, p)
        return 1 if c > 0 else (-1 if c < 0 else 0)

    def update(self, detections: list[Detection]) -> list[CrossingEvent]:
        if self._frame_size is None:
            raise RuntimeError("Cần gọi set_frame_size() trước update()")

        self.frame_index += 1
        events: list[CrossingEvent] = []

        for det in detections:
            if det.track_id is None:
                continue
            point = det.anchor(self.anchor)
            side = self._side(point)
            state = self._tracks.get(det.track_id)

            if state is None:
                state = _TrackState(point, side, self.frame_index)
                self._tracks[det.track_id] = state
                self._apply_vote(state, det)
                continue

            self._apply_vote(state, det)
            if (
                not state.counted
                and side != 0
                and state.last_side != 0
                and side != state.last_side
                and _segments_intersect(state.last_point, point, self._a, self._b)
            ):
                state.counted = True
                direction = "in" if state.last_side < 0 < side else "out"
                events.append(
                    CrossingEvent(det.track_id, det.class_name, direction, self.frame_index)
                )
                self._register(det.class_name, direction)

            state.last_point = point
            if side != 0:
                state.last_side = side
            state.last_frame = self.frame_index

        self._forget_stale_tracks()
        return events

    def _apply_vote(self, state: _TrackState, det: Detection) -> None:
        class_id, class_name = state.vote(det)
        if self.class_voting:
            det.class_id, det.class_name = class_id, class_name

    def _register(self, class_name: str, direction: str) -> None:
        self.counts.total += 1
        self.counts.by_class[class_name] = self.counts.by_class.get(class_name, 0) + 1
        self.counts.by_direction[direction] += 1

    def _forget_stale_tracks(self) -> None:
        limit = self.frame_index - self.max_age_frames
        stale = [tid for tid, st in self._tracks.items() if st.last_frame < limit]
        for tid in stale:
            del self._tracks[tid]

    def reset(self) -> None:
        self._tracks.clear()
        self.frame_index = 0
        self.counts = LineCounts()

    @property
    def active_tracks(self) -> int:
        return len(self._tracks)
