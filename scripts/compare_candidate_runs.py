#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    return parser.parse_args()


def load_summary(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    ref = load_summary(Path(args.reference).resolve())
    cand = load_summary(Path(args.candidate).resolve())

    report = {
        "reference": str(Path(args.reference).resolve()),
        "candidate": str(Path(args.candidate).resolve()),
        "delta_sr": float(cand.get("sr", 0.0)) - float(ref.get("sr", 0.0)),
        "delta_spl": float(cand.get("spl", 0.0)) - float(ref.get("spl", 0.0)),
        "delta_soft_spl": (float(cand.get("soft_spl")) - float(ref.get("soft_spl"))) if cand.get("soft_spl") is not None and ref.get("soft_spl") is not None else None,
        "reference_failure_counts": ref.get("failure_counts", {}),
        "candidate_failure_counts": cand.get("failure_counts", {}),
        "reference_candidate_event_counts": ref.get("candidate_event_counts", {}),
        "candidate_candidate_event_counts": cand.get("candidate_event_counts", {}),
        "candidate_accept_rate_delta": float(cand.get("candidate_accept_rate", 0.0)) - float(ref.get("candidate_accept_rate", 0.0)),
        "candidate_reject_rate_delta": float(cand.get("candidate_reject_rate", 0.0)) - float(ref.get("candidate_reject_rate", 0.0)),
        "candidate_revoke_count_delta": int(cand.get("candidate_revoke_count", 0) or 0) - int(ref.get("candidate_revoke_count", 0) or 0),
        "mean_obs_before_accept_delta": (
            float(cand.get("mean_observations_before_accept")) - float(ref.get("mean_observations_before_accept"))
            if cand.get("mean_observations_before_accept") is not None and ref.get("mean_observations_before_accept") is not None
            else None
        ),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
