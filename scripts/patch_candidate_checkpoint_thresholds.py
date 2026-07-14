#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-ckpt", required=True)
    parser.add_argument("--threshold-report-json", required=True)
    parser.add_argument("--output-ckpt", required=True)
    return parser.parse_args()


def main() -> None:
    try:
        import torch
    except Exception as exc:
        raise SystemExit(f"torch is required: {exc}") from exc

    args = parse_args()
    payload = torch.load(args.input_ckpt, map_location="cpu")
    report = json.loads(Path(args.threshold_report_json).read_text(encoding="utf-8"))
    thresholds = report.get("thresholds") or {}

    payload["accept_threshold"] = float(thresholds["accept_threshold"])
    payload["reject_threshold"] = float(thresholds["reject_threshold"])
    payload["revoke_threshold"] = float(thresholds.get("revoke_threshold", thresholds["reject_threshold"]))

    output_path = Path(args.output_ckpt)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)


if __name__ == "__main__":
    main()
