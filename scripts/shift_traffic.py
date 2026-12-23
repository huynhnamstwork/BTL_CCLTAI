"""Shift Nginx canary traffic weights between api-v1 and api-v2 without downtime.

Usage:
    python scripts/shift_traffic.py 90 10
    python scripts/shift_traffic.py 50 50
    python scripts/shift_traffic.py 0 100
    python scripts/shift_traffic.py 100 0
    python scripts/shift_traffic.py 100 0 --dry-run
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE = REPO_ROOT / "nginx" / "nginx.conf.template"
DEFAULT_OUTPUT = REPO_ROOT / "nginx" / "nginx.conf"


def _format_server_line(host: str, weight: int) -> str:
    """Nginx rejects weight=0, so mark zero-traffic upstreams as down."""
    if weight == 0:
        return f"server {host} down;"
    return f"server {host} weight={weight};"


def render_nginx_config(
    v1_weight: int,
    v2_weight: int,
    template_path: Path = DEFAULT_TEMPLATE,
) -> str:
    """Render nginx.conf content from template for the requested traffic split."""
    if v1_weight < 0 or v2_weight < 0:
        raise ValueError("Weights must be non-negative integers.")
    if v1_weight == 0 and v2_weight == 0:
        raise ValueError("At least one upstream weight must be greater than 0.")

    template = template_path.read_text(encoding="utf-8")
    v1_line = _format_server_line("api-v1:8000", v1_weight)
    v2_line = _format_server_line("api-v2:8000", v2_weight)

    return template.replace("{{V1_SERVER}}", v1_line).replace("{{V2_SERVER}}", v2_line)


def _run_cmd(args: list[str]) -> None:
    print(f"[cmd] {' '.join(args)}")
    result = subprocess.run(args, check=False, capture_output=True, text=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        stderr = result.stderr.strip() or "(no stderr)"
        raise RuntimeError(f"Command failed ({result.returncode}): {stderr}")


def shift_traffic(
    v1_weight: int,
    v2_weight: int,
    template_path: Path = DEFAULT_TEMPLATE,
    output_path: Path = DEFAULT_OUTPUT,
    dry_run: bool = False,
) -> str:
    """Write nginx.conf in-place (preserves Docker bind-mount inode) and reload Nginx."""
    rendered = render_nginx_config(v1_weight, v2_weight, template_path=template_path)

    if dry_run:
        print(f"[dry-run] Target split: api-v1={v1_weight}, api-v2={v2_weight}")
        print(rendered)
        return rendered

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Overwrite in-place so Docker Desktop single-file bind mounts see the update
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(rendered)

    print(f"[ok] Updated {output_path} -> api-v1={v1_weight}, api-v2={v2_weight}")
    _run_cmd(["docker", "compose", "exec", "-T", "nginx", "nginx", "-t"])
    _run_cmd(["docker", "compose", "exec", "-T", "nginx", "nginx", "-s", "reload"])
    print(f"[ok] Nginx reloaded cleanly (v1={v1_weight}, v2={v2_weight}).")
    return rendered


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shift Nginx canary traffic weights between api-v1 and api-v2."
    )
    parser.add_argument("v1_weight", type=int, help="Weight for api-v1 (0..100+)")
    parser.add_argument("v2_weight", type=int, help="Weight for api-v2 (0..100+)")
    parser.add_argument(
        "--template",
        type=Path,
        default=DEFAULT_TEMPLATE,
        help="Path to nginx.conf.template",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to active nginx.conf",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print rendered nginx.conf without writing or reloading Nginx",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        shift_traffic(
            v1_weight=args.v1_weight,
            v2_weight=args.v2_weight,
            template_path=args.template,
            output_path=args.output,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())