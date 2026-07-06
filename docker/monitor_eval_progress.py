#!/usr/bin/env python3
"""Aggregate progress display for parallel VLFM eval workers.

Reads worker_*.progress JSON files written by vlfm_trainer and shows total
completed / total episodes across all workers.

Usage:
  python3 docker/monitor_eval_progress.py --dir eval_logs
  python3 docker/monitor_eval_progress.py --dir eval_logs --wait-pids 1234 5678
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path


def read_progress_files(progress_dir: Path) -> tuple[int, int, int, int]:
    """Return (completed, total, successes, active_workers)."""
    completed = 0
    total = 0
    successes = 0
    active = 0
    for pf in sorted(progress_dir.glob("worker_*.progress")):
        try:
            data = json.loads(pf.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        c = int(data.get("completed", 0))
        t = int(data.get("total", 0))
        s = int(data.get("successes", 0))
        completed += c
        total += t
        successes += s
        if t > 0 and c < t:
            active += 1
    return completed, total, successes, active


def pids_alive(pids: list[int]) -> bool:
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat"):
                return True
        except OSError:
            continue
    return False


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "??:??:??"
    total_sec = int(seconds)
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_bar(completed: int, total: int, width: int = 36) -> str:
    if total <= 0:
        return "[" + "-" * width + "]"
    frac = min(1.0, completed / total)
    filled = int(width * frac)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def main() -> int:
    def _on_sigint(_sig, _frame) -> None:
        sys.stdout.write("\n")
        raise SystemExit(130)

    signal.signal(signal.SIGINT, _on_sigint)

    parser = argparse.ArgumentParser(description="Monitor VLFM eval progress across workers")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("eval_logs"),
        help="Directory containing worker_*.progress files",
    )
    parser.add_argument(
        "--total",
        type=int,
        default=0,
        help="Override total episodes (default: sum from progress files)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Poll interval in seconds",
    )
    parser.add_argument(
        "--wait-pids",
        type=int,
        nargs="*",
        default=[],
        help="Worker PIDs; monitor exits when all are dead and progress is complete",
    )
    args = parser.parse_args()

    progress_dir = args.dir
    if not progress_dir.is_dir():
        print(f"Progress dir not found: {progress_dir}", file=sys.stderr)
        return 1

    bar_total = args.total
    start_time = time.time()
    last_completed = -1
    rate_anchor_time = start_time
    rate_anchor_completed = 0

    while True:
        completed, summed_total, successes, active = read_progress_files(progress_dir)
        total = bar_total if bar_total > 0 else summed_total
        if total <= 0:
            total = 2000

        if completed != last_completed:
            if completed > 0 and last_completed < completed:
                rate_anchor_time = time.time()
                rate_anchor_completed = completed
            last_completed = completed

        elapsed = time.time() - start_time
        sr = (successes / completed * 100) if completed > 0 else 0.0
        bar = format_bar(completed, total)
        if completed > 0:
            rate_elapsed = max(time.time() - rate_anchor_time, 0.001)
            rate_completed = completed - rate_anchor_completed
            if rate_completed <= 0:
                rate_completed = completed
                rate_elapsed = elapsed
            sec_per_ep = rate_elapsed / rate_completed
            remaining = (total - completed) * sec_per_ep
            timing = (
                f"[{format_duration(elapsed)}<{format_duration(remaining)}, "
                f"{sec_per_ep:.1f}s/ep]"
            )
        else:
            timing = f"[{format_duration(elapsed)}<?, ?s/ep]"
        line = (
            f"Eval (all workers) {bar} {completed}/{total} ep {timing} "
            f"| SR {sr:.1f}% ({successes}/{completed}) | active {active}"
        )
        sys.stdout.write("\033[2K\r" + line)
        sys.stdout.flush()

        workers_done = active == 0 and completed > 0
        pids_done = not args.wait_pids or not pids_alive(args.wait_pids)
        progress_done = completed >= total and summed_total > 0
        workers_failed = pids_done and completed == 0 and summed_total == 0

        if progress_done or (workers_done and pids_done):
            break
        if workers_failed:
            sys.stdout.write("\n")
            print(
                "ERROR: All workers exited with 0 progress. "
                f"Check {progress_dir}/worker_*.log",
                file=sys.stderr,
            )
            return 1

        time.sleep(args.interval)

    sys.stdout.write("\n")
    elapsed = time.time() - start_time
    if completed > 0:
        print(
            f"Finished: {completed}/{total} episodes in {format_duration(elapsed)}, "
            f"SR={successes}/{completed} ({successes / completed * 100:.2f}%), "
            f"avg {elapsed / completed:.1f}s/ep"
        )
    else:
        print("No progress recorded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
