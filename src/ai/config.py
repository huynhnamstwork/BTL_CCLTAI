"""Cấu hình Core AI: đọc biến môi trường (MODEL_PATH, MODEL_VERSION...) và file YAML vạch ảo.

Hỗ trợ cả 2 định dạng toạ độ vạch trong `configs/counting_line.example.yaml`:
    - Toạ độ chuẩn hoá [0.0..1.0]: vd start: [0.0, 0.6], end: [1.0, 0.6]
    - Toạ độ pixel (> 1.0)       : vd start: [100, 400], end: [900, 400]
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.ai.types import LineCoords

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LINE_CONFIG = REPO_ROOT / "configs" / "counting_line.example.yaml"

COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
VEHICLE_NAME_TO_ID: dict[str, int] = {name: cid for cid, name in COCO_VEHICLE_CLASSES.items()}


def parse_line(value: str | Sequence[float]) -> LineCoords:
    """Chuẩn hoá & kiểm tra 4 số (x1, y1, x2, y2). Hỗ trợ cả chuẩn hoá [0..1] lẫn pixel."""
    try:
        if isinstance(value, str):
            parts = [float(x) for x in value.strip().strip("[]()").split(",") if x.strip()]
        else:
            parts = [float(x) for x in value]
    except (TypeError, ValueError) as exc:
        raise ValueError("Vạch đếm phải là 4 số dạng x1,y1,x2,y2") from exc
    if len(parts) != 4:
        raise ValueError("Vạch đếm cần đúng 4 số x1,y1,x2,y2")
    if any(p < 0.0 for p in parts):
        raise ValueError("Toạ độ vạch đếm không được âm")
    x1, y1, x2, y2 = parts
    if (x1, y1) == (x2, y2):
        raise ValueError("Hai điểm đầu và cuối của vạch đếm không được trùng nhau")
    return (x1, y1, x2, y2)


def is_normalized_line(line: LineCoords) -> bool:
    """Toạ độ <= 1.0 được hiểu là toạ độ chuẩn hoá [0..1]; lớn hơn 1.0 là toạ độ pixel."""
    return all(0.0 <= p <= 1.0 for p in line)


def parse_vehicle_class(item: Any) -> int:
    if isinstance(item, int) and not isinstance(item, bool) and item in COCO_VEHICLE_CLASSES:
        return item
    if isinstance(item, str):
        token = item.strip().lower()
        if token.isdigit() and int(token) in COCO_VEHICLE_CLASSES:
            return int(token)
        if token in VEHICLE_NAME_TO_ID:
            return VEHICLE_NAME_TO_ID[token]
    raise ValueError(f"Loại phương tiện không hợp lệ: {item!r} (hỗ trợ: {list(VEHICLE_NAME_TO_ID)})")


def parse_vehicle_classes(value: str | Sequence[Any]) -> list[int]:
    if isinstance(value, str):
        items = [x.strip() for x in value.strip().strip("[]").split(",") if x.strip()]
    else:
        items = list(value)
    if not items:
        raise ValueError("vehicle_classes không được rỗng")
    return sorted({parse_vehicle_class(x) for x in items})


def _extract_line_coords(node: Any) -> LineCoords:
    if isinstance(node, (str, list, tuple)):
        if (
            isinstance(node, (list, tuple))
            and len(node) == 2
            and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in node)
        ):
            return parse_line([node[0][0], node[0][1], node[1][0], node[1][1]])
        return parse_line(node)
    if isinstance(node, dict):
        if "start" in node and "end" in node:
            s, e = node["start"], node["end"]
            return parse_line([s[0], s[1], e[0], e[1]])
        if "points" in node:
            return _extract_line_coords(node["points"])
        if "line" in node:
            return _extract_line_coords(node["line"])
        if all(k in node for k in ("x1", "y1", "x2", "y2")):
            return parse_line([node["x1"], node["y1"], node["x2"], node["y2"]])
    raise ValueError(f"Định dạng vạch đếm trong YAML không hợp lệ: {node!r}")


def _fallback_parse_yaml(text: str) -> dict[str, Any]:
    """Parser tối giản khi môi trường CI không cài PyYAML."""
    data: dict[str, Any] = {}
    lines_list: list[dict[str, Any]] = []
    current_line: dict[str, Any] | None = None
    in_lines = False

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if stripped.startswith("source:"):
            data["source"] = stripped.split(":", 1)[1].strip().strip("\"'")
            in_lines = False
        elif stripped.startswith("anchor:"):
            data["anchor"] = stripped.split(":", 1)[1].strip().strip("\"'")
        elif stripped.startswith("classes:"):
            val = stripped.split(":", 1)[1].strip().strip("[]")
            if val:
                data["classes"] = [x.strip().strip("\"'") for x in val.split(",") if x.strip()]
            in_lines = False
        elif stripped == "lines:":
            in_lines = True
        elif in_lines and stripped.startswith("- "):
            current_line = {}
            lines_list.append(current_line)
            rest = stripped[2:].strip()
            if ":" in rest:
                k, v = rest.split(":", 1)
                current_line[k.strip()] = v.strip().strip("\"'")
        elif in_lines and current_line is not None and ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip()
            if v.startswith("[") and v.endswith("]"):
                nums = [float(x) for x in re.split(r"\s*,\s*", v[1:-1].strip()) if x]
                current_line[k] = nums
            else:
                current_line[k] = v.strip("\"'")

    if lines_list:
        data["lines"] = lines_list
    return data


def load_counting_line_yaml(path: str | Path) -> dict[str, Any]:
    """Đọc cấu hình vạch ảo từ YAML (tương thích `configs/counting_line.example.yaml`)."""
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình vạch ảo: {yaml_path}")
    text = yaml_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        raw = yaml.safe_load(text) or {}
    except ImportError:
        raw = _fallback_parse_yaml(text)

    if not isinstance(raw, dict):
        raise TypeError("File YAML cấu hình vạch ảo phải có dạng mapping")

    lines_map: dict[str, LineCoords] = {}
    if isinstance(raw.get("lines"), list):
        for idx, item in enumerate(raw["lines"]):
            if isinstance(item, dict):
                name = str(item.get("name", f"line_{idx + 1}"))
                lines_map[name] = _extract_line_coords(item)
    elif isinstance(raw.get("lines"), dict):
        for name, item in raw["lines"].items():
            lines_map[str(name)] = _extract_line_coords(item)

    if isinstance(raw.get("streams"), dict):
        for name, item in raw["streams"].items():
            lines_map[str(name)] = _extract_line_coords(item)

    default_line: LineCoords | None = None
    line_node = raw.get("counting_line", raw.get("count_line", raw.get("line")))
    if line_node is not None:
        default_line = _extract_line_coords(line_node)
    elif lines_map:
        default_line = next(iter(lines_map.values()))

    anchor = None
    if isinstance(line_node, dict) and "anchor" in line_node:
        anchor = str(line_node["anchor"])
    elif "anchor" in raw:
        anchor = str(raw["anchor"])

    classes_raw = raw.get("classes", raw.get("vehicle_classes"))
    vehicle_classes = parse_vehicle_classes(classes_raw) if classes_raw else None

    return {
        "source": raw.get("source"),
        "lines": lines_map,
        "default_line": default_line,
        "anchor": anchor,
        "vehicle_classes": vehicle_classes,
    }


@dataclass
class AIConfig:
    """Cấu hình đầy đủ của Core AI (đọc từ biến môi trường + YAML vạch ảo)."""

    model_version: str = "v1"
    model_path: str = ""
    model_name: str = "yolo11n.pt"
    model_dir: Path = field(default_factory=lambda: REPO_ROOT / "models")
    device: str = "cpu"
    conf_threshold: float = 0.30
    iou_threshold: float = 0.50
    img_size: int = 640
    vehicle_classes: list[int] = field(default_factory=lambda: list(COCO_VEHICLE_CLASSES))
    tracker: str = "bytetrack.yaml"
    counting_line_config: Path | None = None
    count_line: LineCoords = (0.0, 0.6, 1.0, 0.6)
    count_anchor: str = "bottom"
    lines: dict[str, LineCoords] = field(default_factory=dict)
    track_max_age_frames: int = 90
    default_frame_rate: int = 30
    stream_ttl_seconds: int = 300
    max_streams: int = 20
    class_voting: bool = True
    max_frames: int = 0
    frame_stride: int = 1

    def __post_init__(self) -> None:
        if not 0.0 <= self.conf_threshold <= 1.0:
            raise ValueError("conf_threshold phải nằm trong [0, 1]")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold phải nằm trong [0, 1]")
        if self.img_size < 160 or self.img_size % 32 != 0:
            raise ValueError("img_size phải >= 160 và chia hết cho 32")
        if self.count_anchor not in ("bottom", "center"):
            raise ValueError("count_anchor phải là 'bottom' hoặc 'center'")
        self.vehicle_classes = parse_vehicle_classes(self.vehicle_classes)
        self.count_line = parse_line(self.count_line)

        if not self.model_dir.is_absolute():
            self.model_dir = (REPO_ROOT / self.model_dir).resolve()

        if self.model_path:
            p = Path(self.model_path)
            if not p.is_absolute():
                p = (self.model_dir / p) if p.parent == Path(".") else (REPO_ROOT / p).resolve()
            self.model_path = str(p)
            self.model_name = p.name
        else:
            name = Path(self.model_name)
            resolved = name if name.is_absolute() else (self.model_dir / name)
            self.model_path = str(resolved)
            self.model_name = resolved.name

    @property
    def class_names(self) -> dict[int, str]:
        return {c: COCO_VEHICLE_CLASSES[c] for c in self.vehicle_classes}

    def get_line(self, line_id: str | None = None) -> LineCoords:
        if line_id and line_id in self.lines:
            return self.lines[line_id]
        return self.count_line

    def public_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "device": self.device,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "img_size": self.img_size,
            "vehicle_classes": self.class_names,
            "tracker": self.tracker,
            "counting_line_config": (
                str(self.counting_line_config) if self.counting_line_config else None
            ),
            "count_line": list(self.count_line),
            "count_anchor": self.count_anchor,
            "class_voting": self.class_voting,
        }

    @classmethod
    def from_env(
        cls,
        model_version: str | None = None,
        model_path: str | None = None,
        counting_line_config: str | Path | None = None,
        **overrides: Any,
    ) -> AIConfig:
        """Khởi tạo cấu hình từ biến môi trường + file YAML vạch ảo."""
        env = os.environ
        version = model_version or env.get("MODEL_VERSION", "v1")
        default_model = "yolo26n.pt" if version == "v2" else "yolo11n.pt"

        raw_path = model_path if model_path is not None else env.get("MODEL_PATH", "")
        model_name = env.get("MODEL_NAME", default_model)
        model_dir = Path(env.get("MODEL_DIR", str(REPO_ROOT / "models")))

        # Đọc YAML vạch ảo (ưu tiên tham số truyền vào -> biến môi trường -> file mặc định)
        yaml_env = env.get("COUNTING_LINE_CONFIG")
        yaml_target = counting_line_config or yaml_env
        yaml_path: Path | None = None
        if yaml_target:
            p = Path(yaml_target)
            yaml_path = p if p.is_absolute() else (REPO_ROOT / p).resolve()
        elif DEFAULT_LINE_CONFIG.is_file():
            yaml_path = DEFAULT_LINE_CONFIG

        yaml_cfg: dict[str, Any] = {}
        if yaml_path is not None:
            yaml_cfg = load_counting_line_yaml(yaml_path)

        count_line_val: Any = yaml_cfg.get("default_line") or (0.0, 0.6, 1.0, 0.6)
        if env.get("COUNT_LINE"):
            count_line_val = parse_line(env["COUNT_LINE"])

        anchor = env.get("COUNT_ANCHOR") or yaml_cfg.get("anchor") or "bottom"
        classes_val: Any = yaml_cfg.get("vehicle_classes") or list(COCO_VEHICLE_CLASSES)
        if env.get("VEHICLE_CLASSES"):
            classes_val = parse_vehicle_classes(env["VEHICLE_CLASSES"])

        kwargs: dict[str, Any] = {
            "model_version": version,
            "model_path": raw_path,
            "model_name": model_name,
            "model_dir": model_dir,
            "device": env.get("DEVICE", "cpu"),
            "conf_threshold": float(env.get("CONF_THRESHOLD", "0.30")),
            "iou_threshold": float(env.get("IOU_THRESHOLD", "0.50")),
            "img_size": int(env.get("IMG_SIZE", "640")),
            "vehicle_classes": classes_val,
            "tracker": env.get("TRACKER", "bytetrack.yaml"),
            "counting_line_config": yaml_path,
            "count_line": count_line_val,
            "count_anchor": anchor,
            "lines": yaml_cfg.get("lines", {}),
            "class_voting": env.get("CLASS_VOTING", "true").lower() not in ("0", "false", "no"),
            "max_frames": int(env.get("MAX_FRAMES", "0")),
            "frame_stride": max(1, int(env.get("FRAME_STRIDE", "1"))),
        }
        for k, v in overrides.items():
            if v is not None:
                kwargs[k] = parse_line(v) if k == "count_line" else v
        return cls(**kwargs)
