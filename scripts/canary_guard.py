"""Monitor Prometheus metrics for api-v2 and automatically rollback to api-v1.

Usage:
    python scripts/canary_guard.py
    python scripts/canary_guard.py --max-error-rate 0.2 --max-latency 2.0 --interval 5
    python scripts/canary_guard.py --once
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# Support running both as `python scripts/canary_guard.py` and as a module
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from shift_traffic import shift_traffic  # noqa: E402


@dataclass
class CanarySnapshot:
    v2_total: float
    v2_error_rate: float
    v2_p95_latency_s: float


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def query_prometheus(prometheus_url: str, promql: str, timeout_s: float = 5.0) -> float:
    """Execute an instant PromQL query and return the scalar value (0.0 if empty)."""
    base = prometheus_url.rstrip("/")
    params = urllib.parse.urlencode({"query": promql})
    url = f"{base}/api/v1/query?{params}"

    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {payload}")

    results = payload.get("data", {}).get("result", [])
    if not results:
        return 0.0

    raw_val = results[0]["value"][1]
    val = float(raw_val)
    if math.isnan(val) or math.isinf(val):
        return 0.0
    return val


def fetch_v2_snapshot(prometheus_url: str, window: str) -> CanarySnapshot:
    """Fetch total requests, error rate, and p95 latency for model_version='v2'."""
    total_q = 'sum(inference_requests_total{model_version="v2"})'
    error_rate_q = (
        f'sum(rate(inference_requests_total{{model_version="v2",status="error"}}[{window}])) '
        f'/ clamp_min(sum(rate(inference_requests_total{{model_version="v2"}}[{window}])), 1e-6)'
    )
    p95_q = (
        f"histogram_quantile(0.95, "
        f'sum(rate(inference_latency_seconds_bucket{{model_version="v2"}}[{window}])) by (le))'
    )

    return CanarySnapshot(
        v2_total=query_prometheus(prometheus_url, total_q),
        v2_error_rate=query_prometheus(prometheus_url, error_rate_q),
        v2_p95_latency_s=query_prometheus(prometheus_url, p95_q),
    )


def evaluate_snapshot(
    snapshot: CanarySnapshot,
    min_requests: int,
    max_error_rate: float,
    max_latency_s: float,
) -> tuple[bool, str]:
    """Return (is_unhealthy, reason)."""
    if snapshot.v2_total < min_requests:
        return False, f"waiting_for_traffic ({snapshot.v2_total:.0f}/{min_requests})"

    reasons: list[str] = []
    if snapshot.v2_error_rate > max_error_rate:
        reasons.append(
            f"error_rate={snapshot.v2_error_rate * 100:.1f}% > {max_error_rate * 100:.1f}%"
        )
    if snapshot.v2_p95_latency_s > max_latency_s:
        reasons.append(
            f"p95_latency={snapshot.v2_p95_latency_s:.2f}s > {max_latency_s:.2f}s"
        )

    if reasons:
        return True, "; ".join(reasons)
    return False, "healthy"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch api-v2 metrics in Prometheus and rollback Nginx on failure."
    )
    parser.add_argument(
        "--prometheus-url",
        default="http://localhost:9090",
        help="Base URL of Prometheus server (default: http://localhost:9090)",
    )
    parser.add_argument(
        "--window",
        default="1m",
        help="PromQL rate window (default: 1m)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Polling interval in seconds (default: 5)",
    )
    parser.add_argument(
        "--min-requests",
        type=int,
        default=5,
        help="Minimum cumulative v2 requests before checking thresholds (default: 5)",
    )
    parser.add_argument(
        "--max-error-rate",
        type=float,
        default=0.20,
        help="Maximum allowed error rate as decimal 0..1 (default: 0.20)",
    )
    parser.add_argument(
        "--max-latency",
        type=float,
        default=2.0,
        help="Maximum allowed p95 latency in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--consecutive",
        type=int,
        default=2,
        help="Consecutive unhealthy polls required before rollback (default: 2)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write nginx.conf or reload Nginx on rollback",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single check and exit",
    )
    parser.add_argument(
        "--keep-running",
        action="store_true",
        help="Continue watching after a rollback instead of exiting",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bad_streak = 0

    print(
        f"[{_now()}] canary_guard started | prom={args.prometheus_url} | "
        f"window={args.window} | max_err={args.max_error_rate * 100:.1f}% | "
        f"max_p95={args.max_latency:.2f}s | consecutive={args.consecutive}"
    )

    while True:
        try:
            snap = fetch_v2_snapshot(args.prometheus_url, args.window)
            unhealthy, reason = evaluate_snapshot(
                snap,
                min_requests=args.min_requests,
                max_error_rate=args.max_error_rate,
                max_latency_s=args.max_latency,
            )

            status_label = "ALERT" if unhealthy else "OK"
            print(
                f"[{_now()}] {status_label} | v2_total={snap.v2_total:.0f} | "
                f"err={snap.v2_error_rate * 100:.1f}% | "
                f"p95={snap.v2_p95_latency_s:.2f}s | {reason}"
            )

            if unhealthy:
                bad_streak += 1
                if bad_streak >= args.consecutive:
                    print(
                        f"[{_now()}] ROLLBACK TRIGGERED "
                        f"({bad_streak}/{args.consecutive}): shifting to 100% api-v1..."
                    )
                    shift_traffic(100, 0, dry_run=args.dry_run)
                    bad_streak = 0
                    if not args.keep_running:
                        return 0
            else:
                bad_streak = 0

        except Exception as exc:
            print(f"[{_now()}] WARN | Prometheus check error: {exc}", file=sys.stderr)

        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())