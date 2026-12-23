"""Unit tests cho Core AI (thuần Python, chạy được trên CI không cần YOLO/OpenCV/NumPy)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.ai.config import DEFAULT_LINE_CONFIG, AIConfig, load_counting_line_yaml
from src.ai.line_counter import LineCounter
from src.ai.pipeline import CountingPipeline
from src.ai.stream import StreamManager
from src.ai.types import Detection
from src.ai.yolo_counter import YOLOVehicleCounter
from src.app.counter import get_counter
from src.app.main import create_app


# ----------------------------------------------------------------- fakes thuần Python
class _FakeFrame:
    ndim = 3
    shape = (1000, 1000, 3)


class _FakeTensor:
    def __init__(self, rows: list):
        self._rows = rows

    def cpu(self):
        return self

    def numpy(self):
        return self._rows

    def astype(self, _dtype):
        return [int(x) for x in self._rows]


class _FakeBoxes:
    def __init__(self, rows: list[tuple[float, float, float, float, float, int]]):
        self.data = rows
        self.xyxy = _FakeTensor([r[:4] for r in rows])
        self.conf = _FakeTensor([r[4] for r in rows])
        self.cls = _FakeTensor([r[5] for r in rows])

    def __len__(self) -> int:
        return len(self.data)

    def cpu(self):
        return self

    def numpy(self):
        return self


class _FakeDetector:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def infer(self, _frame):
        rows = self.script[self.calls % len(self.script)]
        self.calls += 1
        return SimpleNamespace(boxes=_FakeBoxes(rows))


class _FakeTracker:
    def __init__(self, fps: int = 30):
        self.fps = fps

    def update(self, boxes, _img=None):
        out = []
        for idx, row in enumerate(boxes.data, start=1):
            x1, y1, x2, y2, conf, cls_id = row
            out.append((x1, y1, x2, y2, idx, conf, cls_id, idx - 1))
        return out


# ----------------------------------------------------------------- config & YAML
def test_load_repo_example_yaml() -> None:
    cfg = load_counting_line_yaml(DEFAULT_LINE_CONFIG)
    assert "line_1" in cfg["lines"]
    assert cfg["lines"]["line_1"] == (100.0, 400.0, 900.0, 400.0)
    assert cfg["vehicle_classes"] == [2, 3, 5, 7]


def test_config_reads_model_path_and_version_from_env(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_VERSION", "v2")
    monkeypatch.setenv("MODEL_PATH", "models/yolo26n.pt")
    monkeypatch.setenv("VEHICLE_CLASSES", "car,bus")
    cfg = AIConfig.from_env()
    assert cfg.model_version == "v2"
    assert cfg.model_name == "yolo26n.pt"
    assert cfg.model_path.endswith("yolo26n.pt")
    assert cfg.class_names == {2: "car", 5: "bus"}
    assert cfg.get_line("line_1") == (100.0, 400.0, 900.0, 400.0)


def test_config_supports_normalized_yaml(tmp_path: Path) -> None:
    yml = tmp_path / "line.yaml"
    yml.write_text(
        "lines:\n  - name: main\n    start: [0.0, 0.6]\n    end: [1.0, 0.6]\n"
        "classes: [car, truck]\n",
        encoding="utf-8",
    )
    cfg = AIConfig.from_env(counting_line_config=yml)
    assert cfg.get_line("main") == (0.0, 0.6, 1.0, 0.6)
    assert cfg.class_names == {2: "car", 7: "truck"}


# ----------------------------------------------------------------- LineCounter
def test_line_counter_pixel_and_normalized_coords() -> None:
    c_px = LineCounter((100.0, 400.0, 900.0, 400.0))
    c_px.set_frame_size(1280, 720)
    assert c_px.line_px == (100, 400, 900, 400)

    c_norm = LineCounter((0.0, 0.5, 1.0, 0.5))
    c_norm.set_frame_size(1280, 720)
    assert c_norm.line_px == (0, 360, 1280, 360)


def test_line_counter_counts_once_and_stabilizes_class() -> None:
    c = LineCounter((100.0, 400.0, 900.0, 400.0), class_voting=True)
    c.set_frame_size(1000, 1000)
    # Xe tải đi từ trên xuống cắt vạch y=400, đúng frame cắt vạch bị nháy nhãn bus
    seq = [
        ("truck", 7, 0.85, 320),
        ("truck", 7, 0.80, 370),
        ("bus", 5, 0.55, 430),
        ("truck", 7, 0.85, 390),  # rung ngược lại trên vạch -> không đếm trùng
        ("truck", 7, 0.85, 460),
    ]
    events = []
    for cls_name, cls_id, conf, y in seq:
        det = Detection((460, y - 40, 540, y), conf, cls_id, cls_name, track_id=1)
        events.extend(c.update([det]))
        assert det.class_name == "truck"
    assert len(events) == 1
    assert c.counts.total == 1
    assert c.counts.by_class == {"truck": 1}


def test_stream_manager_lru_and_ttl() -> None:
    now = [0.0]
    mgr = StreamManager(
        _FakeTracker,
        lambda: LineCounter((0.0, 0.5, 1.0, 0.5)),
        max_streams=2,
        ttl_seconds=10,
        clock=lambda: now[0],
    )
    mgr.get("a")
    mgr.get("b")
    mgr.get("a")
    mgr.get("c")
    assert "b" not in mgr and "a" in mgr and "c" in mgr
    now[0] = 100.0
    mgr.get("d")
    assert len(mgr) == 1 and "d" in mgr


# ----------------------------------------------------------------- integration với FastAPI
def test_yolo_counter_wired_with_fastapi() -> None:
    # 2 xe (1 car, 1 motorcycle) đi qua vạch line_1 (y=400)
    script = [
        [(200, 300, 260, 350, 0.9, 2), (500, 310, 540, 360, 0.85, 3)],
        [(200, 380, 260, 440, 0.9, 2), (500, 390, 540, 450, 0.85, 3)],
    ]
    cfg = AIConfig.from_env(model_version="v2", model_path="models/yolo26n.pt")
    pipe = CountingPipeline(cfg, detector=_FakeDetector(script), tracker_factory=_FakeTracker)

    def fake_reader(_source: str, _max_frames: int, _stride: int):
        return 25, iter([_FakeFrame(), _FakeFrame()])

    counter = YOLOVehicleCounter(
        model_version="v2",
        config=cfg,
        pipeline=pipe,
        frame_reader=fake_reader,
    )
    app = create_app(counter=counter)
    client = TestClient(app)

    health = client.get("/health").json()
    assert health["model_version"] == "v2"
    assert "yolo-bytetrack" in health["backend"]

    resp = client.post(
        "/count",
        json={
            "source": "data/sample.mp4",
            "line_id": "line_1",
            "classes": ["car", "motorcycle", "bus", "truck"],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["counts"] == {"car": 1, "motorcycle": 1, "bus": 0, "truck": 0}
    assert body["total"] == 2
    assert body["fps"] > 0


def test_get_counter_factory_returns_yolo_when_mock_disabled(monkeypatch) -> None:
    monkeypatch.setenv("USE_MOCK_MODEL", "false")
    monkeypatch.setenv("MODEL_VERSION", "v2")
    monkeypatch.setenv("MODEL_PATH", "models/yolo26n.pt")
    c = get_counter()
    assert isinstance(c, YOLOVehicleCounter)
    assert c.model_version == "v2"
    assert c.model_path.endswith("yolo26n.pt")


def test_yolo_counter_missing_source_raises() -> None:
    cfg = AIConfig.from_env(model_version="v1")
    pipe = CountingPipeline(cfg, detector=_FakeDetector([[]]), tracker_factory=_FakeTracker)
    counter = YOLOVehicleCounter(config=cfg, pipeline=pipe)
    with pytest.raises((FileNotFoundError, ModuleNotFoundError)):
        counter.count(source="data/khong_ton_tai.mp4")
