#!/usr/bin/env python3
"""Build round-level markdown/json summaries from diagnosis runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_registry(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def failure_counts_for_run(run_dir: Path) -> Dict[str, int]:
    for rel in [
        "failure_taxonomy_main100/failure_taxonomy_summary.json",
        "failure_taxonomy_debug20/failure_taxonomy_summary.json",
        "failure_taxonomy_smoke6/failure_taxonomy_summary.json",
    ]:
        candidate = run_dir / rel
        if candidate.exists():
            payload = load_json(candidate)
            return {k: int(v) for k, v in payload.get("primary_failure_counts", {}).items()}
    return {}


def select_latest_ok(rows: List[Dict[str, Any]], prefix: str, num_expected: str) -> Dict[str, Any] | None:
    matches = [
        row for row in rows
        if row["status"] == "ok" and row["method"] == prefix and row["num_expected"] == num_expected
    ]
    if not matches:
        return None
    return sorted(matches, key=lambda row: row["end_time"])[-1]


def main() -> None:
    args = parse_args()
    registry_path = Path(args.registry).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_registry(registry_path)
    targets = [
        ("baseline_run1", "Baseline run1", "100"),
        ("baseline_run2", "Baseline run2", "100"),
        ("fastslow_run1", "Fast+Slow", "100"),
        ("routea_run1", "Route A", "100"),
    ]

    table_rows: List[Dict[str, Any]] = []
    for method_key, label, num_expected in targets:
        row = select_latest_ok(rows, method_key, num_expected)
        if row is None:
            table_rows.append(
                {
                    "label": label,
                    "N": int(num_expected),
                    "status": "missing",
                }
            )
            continue
        run_dir = Path(row["log_dir"]).resolve()
        summary = load_json(run_dir / "summary.json")
        failures = failure_counts_for_run(run_dir)
        table_rows.append(
            {
                "label": label,
                "N": int(summary["num_expected"]),
                "SR": float(summary["sr"]),
                "SPL": float(summary["spl"]),
                "SoftSPL": float(summary["soft_spl"]) if summary.get("soft_spl") is not None else None,
                "Primary FP": failures.get("semantic_false_positive", 0),
                "FN": failures.get("detector_false_negative", 0),
                "Frontier": failures.get("frontier_search_failure", 0),
                "Last-meter": failures.get("last_meter_failure", 0),
                "Other": failures.get("timeout_or_other", 0) + failures.get("wrong_stop_pose", 0),
                "run_dir": str(run_dir),
                "status": "ok",
            }
        )

    md_lines = [
        "# Round Baseline Summary",
        "",
        "| Method | N | SR | SPL | SoftSPL | Primary FP | FN | Frontier | Last-meter | Other |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table_rows:
        if row["status"] != "ok":
            md_lines.append(f"| {row['label']} | {row['N']} |  |  |  |  |  |  |  |  |")
            continue
        md_lines.append(
            f"| {row['label']} | {row['N']} | {row['SR']:.4f} | {row['SPL']:.4f} | "
            f"{row['SoftSPL']:.4f} | {row['Primary FP']} | {row['FN']} | {row['Frontier']} | "
            f"{row['Last-meter']} | {row['Other']} |"
        )

    (output_dir / "round_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (output_dir / "round_summary.json").write_text(json.dumps(table_rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
