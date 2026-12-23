"""Quản lý trạng thái nhiều luồng camera (tracker + LineCounter) theo stream_id."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

from src.ai.line_counter import LineCounter
from src.ai.tracker import Tracker

TrackerFactory = Callable[[int], Tracker]
CounterFactory = Callable[[], LineCounter]


@dataclass
class StreamSession:
    stream_id: str
    tracker: Tracker
    counter: LineCounter
    created_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock)


class StreamManager:
    """Giữ tối đa `max_streams` luồng; tự xoá luồng quá `ttl_seconds` không hoạt động."""

    def __init__(
        self,
        tracker_factory: TrackerFactory,
        counter_factory: CounterFactory,
        max_streams: int = 20,
        ttl_seconds: int = 300,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._tracker_factory = tracker_factory
        self._counter_factory = counter_factory
        self.max_streams = max_streams
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._sessions: OrderedDict[str, StreamSession] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, stream_id: str, frame_rate: int = 30) -> StreamSession:
        with self._lock:
            now = self._clock()
            self._evict_expired(now)
            session = self._sessions.get(stream_id)
            if session is None:
                if len(self._sessions) >= self.max_streams:
                    self._sessions.popitem(last=False)
                session = StreamSession(
                    stream_id=stream_id,
                    tracker=self._tracker_factory(frame_rate),
                    counter=self._counter_factory(),
                    created_at=now,
                    last_seen=now,
                )
                self._sessions[stream_id] = session
            else:
                self._sessions.move_to_end(stream_id)
            session.last_seen = now
            return session

    def reset(self, stream_id: str | None = None) -> int:
        with self._lock:
            if stream_id is None:
                n = len(self._sessions)
                self._sessions.clear()
                return n
            return 1 if self._sessions.pop(stream_id, None) else 0

    def _evict_expired(self, now: float) -> None:
        expired = [
            sid for sid, s in self._sessions.items() if now - s.last_seen > self.ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]

    def __len__(self) -> int:
        return len(self._sessions)

    def __contains__(self, stream_id: str) -> bool:
        return stream_id in self._sessions

    def summary(self) -> dict[str, dict]:
        with self._lock:
            return {
                sid: {
                    "frames": s.counter.frame_index,
                    "counts": s.counter.counts.to_dict(),
                    "active_tracks": s.counter.active_tracks,
                }
                for sid, s in self._sessions.items()
            }
