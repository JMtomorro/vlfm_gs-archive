#!/usr/bin/env python3
"""Analyze Phase 0 diagnosis from eval logs and/or JSON episode dumps."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

AWARE_ROUTE_A_CAUSES = {
    "false_positive",
    "bad_stop_true_positive",
    "timeout_true_positive",
}

FAILURE_RE = re.compile(r"Episode (\d+) in scene (\S+) failed due to '([^']+)'")
SR_RE = re.compile(r"Eval episodes:.*?SR=([\d.]+)%.*?succ=(\d+)")


def aggregate_failure_causes(causes: List[str]) -> Dict[str, Any]:
    counter = Counter(causes)
    total = sum(counter.values())
    failed = total - counter.get("did_not_fail", 0)
    return {
        "total_episodes": total,
        "failed_episodes": failed,
        "counts": dict(counter),
        "percentages": {k: (v / total * 100.0) if total else 0.0 for k, v in counter.items()},
        "route_a_share_of_failures": sum(counter.get(c, 0) for c in AWARE_ROUTE_A_CAUSES) / failed * 100.0
        if failed
        else 0.0,
    }


def read_json_dir(json_dir: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in sorted(Path(json_dir).glob("*.json")):
        if path.stat().st_size == 0:
            continue
        with open(path, encoding="utf-8") as f:
            records.append(json.load(f))
    return records


def parse_eval_log(log_path: str) -> Dict[str, Any]:
    causes: List[str] = []
    last_sr: Optional[float] = None
    successes = 0

    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = FAILURE_RE.search(line)
            if m:
                causes.append(m.group(3))
            sr = SR_RE.search(line)
            if sr:
                last_sr = float(sr.group(1))
                successes = int(sr.group(2))

    failed = len(causes)
    total = failed + successes if successes else failed
    if last_sr is not None and successes > 0 and last_sr > 0:
        total = max(total, int(round(successes / (last_sr / 100.0))))

    all_causes = causes + ["did_not_fail"] * max(total - failed, 0)
    agg = aggregate_failure_causes(all_causes) if all_causes else {"total_episodes": 0, "failed_episodes": 0, "counts": {}}
    agg["success_rate_from_log"] = last_sr
    agg["successes_from_log"] = successes
    agg["total_episodes_inferred"] = total
    return agg


def compute_sr_upper_bound(counts: Dict[str, int], total: int, successes: int) -> Dict[str, float]:
    failed = total - successes
    fp = sum(counts.get(c, 0) for c in AWARE_ROUTE_A_CAUSES)
    current_sr = successes / total * 100.0 if total else 0.0
    upper_sr = (successes + fp) / total * 100.0 if total else 0.0
    return {
        "current_sr_pct": current_sr,
        "false_positive_count": fp,
        "sr_upper_if_fix_all_fp_pct": upper_sr,
        "potential_sr_gain_pct": upper_sr - current_sr,
    }


def recommend_route(agg: Dict[str, Any]) -> str:
    counts = agg.get("counts", {})
    failed = agg.get("failed_episodes", 0) or 1
    route_a = sum(counts.get(c, 0) for c in AWARE_ROUTE_A_CAUSES)
    route_b = counts.get("never_saw_target_did_not_travel_stairs_feasible", 0)
    route_c = counts.get("never_saw_target_did_not_travel_stairs_likely_infeasible", 0)

    shares = {
        "route_a_target_commitment": route_a / failed,
        "route_b_frontier_priority": route_b / failed,
        "route_c_progress_commitment": route_c / failed,
    }
    best = max(shares, key=shares.get)
    if shares[best] < 0.25:
        return "undetermined_need_more_data"
    return best


def print_report(source: str, agg: Dict[str, Any], records: Optional[List[Dict[str, Any]]] = None) -> None:
    print(f"\n{'=' * 60}")
    print(f"Phase 0 Analysis — {source}")
    print(f"{'=' * 60}")

    counts = agg.get("counts", Counter())
    total = agg.get("total_episodes_inferred") or agg.get("total_episodes", 0)
    successes = agg.get("successes_from_log") or (total - agg.get("failed_episodes", 0))

    print(f"\nEpisodes analyzed: {total}")
    print(f"Failures: {agg.get('failed_episodes', len([c for c in counts if c != 'did_not_fail']))}")
    if agg.get("success_rate_from_log") is not None:
        print(f"SR (from log progress): {agg['success_rate_from_log']:.1f}%")

    print("\nFailure cause distribution:")
    for cause, count in Counter(counts).most_common():
        label = cause.replace("did_not_fail", "success")
        pct = count / total * 100 if total else 0
        print(f"  {label:50s} {count:4d}  ({pct:5.1f}%)")

    if total:
        bounds = compute_sr_upper_bound(dict(counts), total, successes)
        print("\nSR upper-bound estimate (if all false_positive fixed):")
        print(f"  Current SR:     {bounds['current_sr_pct']:.1f}%")
        print(f"  FP failures:    {bounds['false_positive_count']}")
        print(f"  Upper-bound SR: {bounds['sr_upper_if_fix_all_fp_pct']:.1f}%")
        print(f"  Potential gain: +{bounds['potential_sr_gain_pct']:.1f} pp")

    route = recommend_route(agg)
    print(f"\nRecommended AWARE MVP route: {route}")
    print(f"Route A share of failures: {agg.get('route_a_share_of_failures', 0):.1f}%")

    if records:
        margins = [
            r.get("phase0_diagnosis", {}).get("mean_top_margin")
            for r in records
            if r.get("phase0_diagnosis", {}).get("mean_top_margin") is not None
        ]
        switches = [
            r.get("phase0_diagnosis", {}).get("frontier_switch_count", 0) for r in records if "phase0_diagnosis" in r
        ]
        if margins:
            print(f"\nPhase0 frontier metrics (JSON episodes with diagnosis):")
            print(f"  mean_top_margin avg: {sum(margins)/len(margins):.4f}")
        if switches:
            print(f"  frontier_switch_count avg: {sum(switches)/len(switches):.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze AWARE-VLFM Phase 0 diagnosis output")
    parser.add_argument("--json-dir", type=str, help="Directory with episode JSON / phase0_*.json")
    parser.add_argument("--log", type=str, help="Eval log file (grep failure causes + SR)")
    args = parser.parse_args()

    if not args.json_dir and not args.log:
        parser.error("Provide --json-dir and/or --log")

    records: List[Dict[str, Any]] = []
    if args.json_dir:
        records = read_json_dir(args.json_dir)
        causes = [r.get("failure_cause", "unknown") for r in records]
        if not causes and not args.log:
            print(f"No JSON records found in {args.json_dir}")
            return
        if causes:
            agg = aggregate_failure_causes(causes)
            print_report(f"JSON: {args.json_dir}", agg, records)

    if args.log:
        agg = parse_eval_log(args.log)
        print_report(f"LOG: {args.log}", agg)


if __name__ == "__main__":
    main()
