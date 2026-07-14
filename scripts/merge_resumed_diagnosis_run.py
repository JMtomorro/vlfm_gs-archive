#!/usr/bin/env python3
"""Merge a prefix run (interrupted) with a residual resume run into one full main100 artifact."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix-run-dir", required=True, help="Interrupted run with completed raw_json prefix")
    parser.add_argument("--resume-run-dir", required=True, help="Residual run covering remaining episodes")
    parser.add_argument("--resume-start-order", type=int, required=True, help="First original order covered by resume")
    parser.add_argument("--full-manifest", required=True, help="Original full main100 manifest")
    parser.add_argument("--output-run-dir", required=True, help="Combined output run directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prefix = Path(args.prefix_run_dir).resolve()
    resume = Path(args.resume_run_dir).resolve()
    out = Path(args.output_run_dir).resolve()
    start = int(args.resume_start_order)

    if not (resume / "DONE").exists():
        raise SystemExit(f"Resume run not DONE yet: {resume}")

    raw_out = out / "raw_json"
    if out.exists():
        shutil.rmtree(out)
    raw_out.mkdir(parents=True)

    # Copy completed prefix episodes [0, start)
    for src in sorted((prefix / "raw_json").glob("*.json")):
        name = src.name
        if name.startswith("phase0_"):
            body = name[len("phase0_") :]
            order = int(body.split("_", 1)[0])
            if order < start:
                shutil.copy2(src, raw_out / name)
            continue
        order = int(name.split("_", 1)[0])
        if order < start:
            shutil.copy2(src, raw_out / name)

    # Remap residual episodes i -> start+i
    for src in sorted((resume / "raw_json").glob("*.json")):
        name = src.name
        is_phase0 = name.startswith("phase0_")
        body = name[len("phase0_") :] if is_phase0 else name
        local_order = int(body.split("_", 1)[0])
        scene = body.split("_", 1)[1]
        new_order = start + local_order
        new_name = f"{'phase0_' if is_phase0 else ''}{new_order}_{scene}"
        shutil.copy2(src, raw_out / new_name)

    # Lightweight provenance
    (out / "merged_from.json").write_text(
        json.dumps(
            {
                "prefix_run_dir": str(prefix),
                "resume_run_dir": str(resume),
                "resume_start_order": start,
                "full_manifest": str(Path(args.full_manifest).resolve()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    shutil.copy2(args.full_manifest, out / "manifest.json")

    # Reuse postprocess to emit episodes/events/summary
    import subprocess
    import sys

    cmd = [
        sys.executable,
        "scripts/postprocess_diagnosis_run.py",
        "--run-dir",
        str(out),
        "--manifest",
        str(Path(args.full_manifest).resolve()),
        "--raw-json-dir",
        str(raw_out),
    ]
    subprocess.check_call(cmd)
    (out / "DONE").write_text("", encoding="utf-8")
    print(f"Merged run ready: {out}")


if __name__ == "__main__":
    main()
