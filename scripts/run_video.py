"""Chạy pipeline đếm xe trên 1 file video và xuất video kết quả + JSON số liệu báo cáo.

Ví dụ:
    python scripts/run_video.py --video data/MVI_20011.mp4 --model-path models/yolo11n.pt --version v1
    python scripts/run_video.py --video data/MVI_20011.mp4 --model-path models/yolo26n.pt --version v2
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ai.config import AIConfig
from src.ai.pipeline import CountingPipeline
from src.ai.visualize import draw_result

WINDOW = "Vehicle counting (q: thoat, space: tam dung)"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Đếm xe trên video bằng YOLO + ByteTrack")
    p.add_argument("--video", required=True, help="Đường dẫn file video")
    p.add_argument("--model-path", help="Đường dẫn file trọng số YOLO (vd models/yolo26n.pt)")
    p.add_argument("--model", help="Tên file trọng số trong models/ (vd yolo26n.pt)")
    p.add_argument("--version", help="Nhãn phiên bản model (v1, v2...)")
    p.add_argument("--device", help="cpu | cuda")
    p.add_argument("--conf", type=float, help="Ngưỡng tin cậy (mặc định 0.30)")
    p.add_argument("--imgsz", type=int, help="Kích thước ảnh suy luận (mặc định 640)")
    p.add_argument("--line-config", help="File YAML vạch đếm (mặc định configs/counting_line.example.yaml)")
    p.add_argument("--line-id", default="line_1", help="Tên vạch trong YAML (mặc định line_1)")
    p.add_argument("--line", help="Ghi đè vạch đếm x1,y1,x2,y2 (chuẩn hoá 0..1 hoặc pixel)")
    p.add_argument("--max-frames", type=int, default=0, help="Giới hạn số frame (0 = tất cả)")
    p.add_argument("--stride", type=int, default=1, help="Lấy 1 frame mỗi N frame")
    p.add_argument("--output-dir", default=str(ROOT / "outputs"))
    p.add_argument("--no-save", action="store_true", help="Không ghi video kết quả")
    p.add_argument("--show", action="store_true", help="Mở cửa sổ xem trực tiếp")
    return p.parse_args()


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))
    return ordered[idx]


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        sys.exit(f"Không tìm thấy video: {video_path}")

    cfg = AIConfig.from_env(
        model_version=args.version,
        model_path=args.model_path,
        counting_line_config=args.line_config,
        model_name=args.model,
        device=args.device,
        conf_threshold=args.conf,
        img_size=args.imgsz,
        count_line=args.line,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"Không mở được video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    fps = max(1, round(src_fps / args.stride))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[i] Video {video_path.name}: {width}x{height} @ {src_fps:.1f}fps, {total_frames} frame")
    print(f"[i] Model {cfg.model_version} = {cfg.model_name} ({cfg.model_path}) trên {cfg.device}")

    pipeline = CountingPipeline(cfg)
    if args.show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, min(width, 1280), min(height, 720))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{video_path.stem}_{cfg.model_version}"

    writer = None
    if not args.no_save:
        writer = cv2.VideoWriter(
            str(out_dir / f"{stem}.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    latencies: list[float] = []
    confidences: list[float] = []
    last = None
    read_idx = processed = 0
    wall_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            read_idx += 1
            if (read_idx - 1) % args.stride:
                continue
            last = pipeline.process(
                frame,
                stream_id=video_path.stem,
                frame_rate=fps,
                count_line=cfg.count_line if args.line else None,
                line_id=args.line_id,
            )
            processed += 1
            latencies.append(last.timings_ms["total"])
            confidences.extend(d.confidence for d in last.detections)

            for ev in last.new_crossings:
                print(
                    f"    frame {read_idx:5d}: #{ev.track_id} {ev.class_name} "
                    f"cắt vạch ({ev.direction}) -> tổng {last.line_counts.total}"
                )
            if writer is not None or args.show:
                annotated = draw_result(frame, last, copy=False)
                if writer is not None:
                    writer.write(annotated)
                if args.show:
                    cv2.imshow(WINDOW, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord(" "):
                        key = cv2.waitKey(0) & 0xFF
                    if key in (ord("q"), 27):
                        break
            if args.max_frames and processed >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    wall = time.perf_counter() - wall_start
    steady = latencies[5:] if len(latencies) > 10 else latencies
    summary = {
        "video": video_path.name,
        "model": pipeline.detector.info(),
        "settings": cfg.public_dict(),
        "frames_processed": processed,
        "stride": args.stride,
        "counts": last.line_counts.to_dict() if last and last.line_counts else None,
        "latency_ms": {
            "mean": round(statistics.mean(steady), 2) if steady else None,
            "p50": round(percentile(steady, 50), 2),
            "p95": round(percentile(steady, 95), 2),
            "max": round(max(steady), 2) if steady else None,
        },
        "throughput_fps": round(processed / wall, 2) if wall else None,
        "avg_confidence": round(statistics.mean(confidences), 4) if confidences else None,
    }
    (out_dir / f"{stem}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n===== TÓM TẮT =====")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "frames_processed",
                    "counts",
                    "latency_ms",
                    "throughput_fps",
                    "avg_confidence",
                )
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"[✓] Đã lưu kết quả vào {out_dir}")


if __name__ == "__main__":
    main()
