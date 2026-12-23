r"""Ghép chuỗi ảnh trong một thư mục (vd: UA-DETRAC MVI_xxxxx/) thành file video .mp4.

Ví dụ:
    python scripts/images_to_video.py --input "D:\Datasets\UA-DETRAC\MVI_20011" --max-frames 500
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO_DIR = ROOT / "data"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _natural_key(path: Path) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ghép thư mục ảnh liên tiếp thành file video .mp4")
    p.add_argument("--input", required=True, help="Thư mục chứa chuỗi ảnh (vd: MVI_20011)")
    p.add_argument(
        "--output",
        help="File .mp4 đầu ra (mặc định: data/<tên_thư_mục>.mp4)",
    )
    p.add_argument("--fps", type=int, default=25, help="Tốc độ khung hình (UA-DETRAC mặc định 25)")
    p.add_argument("--max-frames", type=int, default=0, help="Giới hạn số frame (0 = lấy hết)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    in_dir = Path(args.input)
    if not in_dir.is_dir():
        sys.exit(f"Không tìm thấy thư mục ảnh: {in_dir}")

    images = sorted(
        (p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=_natural_key,
    )
    if not images:
        sys.exit(f"Không có ảnh (.jpg/.png) nào trong: {in_dir}")

    if args.max_frames > 0:
        images = images[: args.max_frames]

    first = cv2.imread(str(images[0]))
    if first is None:
        sys.exit(f"Không đọc được ảnh đầu tiên: {images[0]}")
    height, width = first.shape[:2]

    out_path = Path(args.output) if args.output else DEFAULT_VIDEO_DIR / f"{in_dir.name}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (width, height),
    )
    if not writer.isOpened():
        sys.exit(f"Không tạo được file video: {out_path}")

    written = 0
    try:
        for img_path in images:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
            written += 1
    finally:
        writer.release()

    duration = written / args.fps if args.fps else 0
    print(f"[✓] Đã ghép {written} ảnh ({width}x{height} @ {args.fps}fps, ~{duration:.1f}s)")
    print(f"[✓] Lưu tại: {out_path}")


if __name__ == "__main__":
    main()
