#!/usr/bin/env python3
"""Episode-level paired analysis with integrity checks and bootstrap CIs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", required=True, help="Path to control episodes.jsonl")
    parser.add_argument("--treatment", required=True, help="Path to treatment episodes.jsonl")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def infer_run_dir(episodes_path: Path) -> Path:
    return episodes_path.resolve().parent


def manifest_sha_from_run(run_dir: Path) -> str:
    path = run_dir / "manifest.sha256"
    if not path.exists():
        raise FileNotFoundError(f"Missing manifest sha in {run_dir}")
    return path.read_text(encoding="utf-8").split()[0]


def order_key(ep: Dict[str, Any]) -> Tuple[Any, Any, Any]:
    return (ep.get("_manifest_order"), ep.get("scene_id"), ep.get("_manifest_source_episode_id"))


def bootstrap_mean_ci(values: Sequence[float], *, samples: int, seed: int) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = random.Random(seed)
    n = len(values)
    means: List[float] = []
    for _ in range(samples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(mean(sample))
    means.sort()
    lo_idx = int(0.025 * (samples - 1))
    hi_idx = int(0.975 * (samples - 1))
    return {
        "mean": mean(values),
        "median": median(values),
        "ci95_low": means[lo_idx],
        "ci95_high": means[hi_idx],
    }


def mcnemar_exact(harmed: int, recovered: int) -> float:
    n = harmed + recovered
    if n == 0:
        return 1.0
    k = min(harmed, recovered)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def action_trace_sha(path: Path) -> str | None:
    actions_path = path / "actions" / "actions.txt"
    if not actions_path.exists():
        return None
    digest = hashlib.sha256(actions_path.read_bytes()).hexdigest()
    return digest


def main() -> None:
    args = parse_args()
    control_path = Path(args.control).resolve()
    treatment_path = Path(args.treatment).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    control = load_jsonl(control_path)
    treatment = load_jsonl(treatment_path)
    if len(control) != len(treatment):
        raise ValueError(f"Episode count mismatch: control={len(control)} treatment={len(treatment)}")
    if not control:
        raise ValueError("No episodes loaded")

    control_run = infer_run_dir(control_path)
    treatment_run = infer_run_dir(treatment_path)
    control_manifest_sha = manifest_sha_from_run(control_run)
    treatment_manifest_sha = manifest_sha_from_run(treatment_run)
    if control_manifest_sha != treatment_manifest_sha:
        raise ValueError(f"Manifest hash mismatch: {control_manifest_sha} vs {treatment_manifest_sha}")

    if [order_key(ep) for ep in control] != [order_key(ep) for ep in treatment]:
        raise ValueError("Episode order mismatch between control and treatment")

    recovered = 0
    harmed = 0
    both_success = 0
    both_fail = 0
    episode_rows: List[Dict[str, Any]] = []
    spl_deltas_all: List[float] = []
    spl_deltas_both_success: List[float] = []
    recovered_spl: List[float] = []
    harmed_rows: List[Dict[str, Any]] = []

    for c_ep, t_ep in zip(control, treatment):
        c_success = int(round(float(c_ep.get("success", 0.0))))
        t_success = int(round(float(t_ep.get("success", 0.0))))
        c_spl = float(c_ep.get("spl", 0.0))
        t_spl = float(t_ep.get("spl", 0.0))
        delta_spl = t_spl - c_spl
        spl_deltas_all.append(delta_spl)
        category = "both_fail"
        if c_success and t_success:
            both_success += 1
            category = "both_success"
            spl_deltas_both_success.append(delta_spl)
        elif (not c_success) and t_success:
            recovered += 1
            category = "recovered"
            recovered_spl.append(t_spl)
        elif c_success and (not t_success):
            harmed += 1
            category = "harmed"
        else:
            both_fail += 1
        row = {
            "order": c_ep.get("_manifest_order"),
            "scene_id": c_ep.get("scene_id"),
            "source_episode_id": c_ep.get("_manifest_source_episode_id"),
            "category": category,
            "control_success": c_success,
            "treatment_success": t_success,
            "control_spl": c_spl,
            "treatment_spl": t_spl,
            "delta_spl": delta_spl,
            "control_failure_cause": c_ep.get("failure_cause"),
            "treatment_failure_cause": t_ep.get("failure_cause"),
        }
        episode_rows.append(row)
        if category == "harmed":
            harmed_rows.append(row)

    n = len(control)
    delta_sr = (recovered - harmed) / n
    result = {
        "integrity": {
            "control_run": str(control_run),
            "treatment_run": str(treatment_run),
            "manifest_sha256_match": True,
            "manifest_sha256": control_manifest_sha,
            "episode_order_match": True,
            "control_action_trace_sha256": action_trace_sha(control_run),
            "treatment_action_trace_sha256": action_trace_sha(treatment_run),
            "num_episodes": n,
        },
        "success_table": {
            "both_success": both_success,
            "harmed": harmed,
            "recovered": recovered,
            "both_fail": both_fail,
            "gross_recovered": recovered,
            "gross_harmed": harmed,
            "net_recovered": recovered - harmed,
            "paired_delta_sr": delta_sr,
            "mcnemar_exact_pvalue": mcnemar_exact(harmed, recovered),
        },
        "spl": {
            "all_episode_delta": bootstrap_mean_ci(
                spl_deltas_all,
                samples=args.bootstrap_samples,
                seed=args.seed,
            ),
            "both_success_delta": bootstrap_mean_ci(
                spl_deltas_both_success,
                samples=args.bootstrap_samples,
                seed=args.seed + 1,
            ),
            "recovered_episode_spl": bootstrap_mean_ci(
                recovered_spl,
                samples=args.bootstrap_samples,
                seed=args.seed + 2,
            ),
        },
        "harmed_episodes": harmed_rows,
        "episodes": episode_rows,
    }

    (output_dir / "paired_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    md = [
        f"# {control_run.name} vs {treatment_run.name}",
        "",
        f"- manifest_sha256: `{control_manifest_sha}`",
        f"- num_episodes: {n}",
        f"- both_success: {both_success}",
        f"- harmed: {harmed}",
        f"- recovered: {recovered}",
        f"- both_fail: {both_fail}",
        f"- net_recovered: {recovered - harmed}",
        f"- paired_delta_sr: {delta_sr:.4f}",
        f"- mcnemar_exact_pvalue: {result['success_table']['mcnemar_exact_pvalue']:.6f}",
        f"- all_episode_delta_spl_mean: {result['spl']['all_episode_delta']['mean']:.4f}",
        f"- all_episode_delta_spl_ci95: [{result['spl']['all_episode_delta']['ci95_low']:.4f}, {result['spl']['all_episode_delta']['ci95_high']:.4f}]",
        f"- both_success_delta_spl_mean: {result['spl']['both_success_delta']['mean']:.4f}",
        f"- recovered_episode_spl_mean: {result['spl']['recovered_episode_spl']['mean']:.4f}",
        "",
        "## Harmed Episodes",
    ]
    if harmed_rows:
        for row in harmed_rows:
            md.append(
                f"- order={row['order']} scene={row['scene_id']} source_ep={row['source_episode_id']} "
                f"control_spl={row['control_spl']:.4f} treatment_spl={row['treatment_spl']:.4f}"
            )
    else:
        md.append("- none")
    (output_dir / "paired_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
