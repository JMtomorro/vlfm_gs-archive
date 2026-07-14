#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    return parser.parse_args()


def load_actions(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_of_actions(actions: list[str]) -> str:
    payload = "\n".join(actions).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    args = parse_args()
    ref_path = Path(args.reference).resolve()
    cand_path = Path(args.candidate).resolve()
    ref_actions = load_actions(ref_path)
    cand_actions = load_actions(cand_path)
    ref_hash = sha256_of_actions(ref_actions)
    cand_hash = sha256_of_actions(cand_actions)

    print(f"reference_lines={len(ref_actions)}")
    print(f"candidate_lines={len(cand_actions)}")
    print(f"reference_sha256={ref_hash}")
    print(f"candidate_sha256={cand_hash}")
    print(f"hash_equal={ref_hash == cand_hash}")

    mismatch_index = None
    for idx, (r, c) in enumerate(zip(ref_actions, cand_actions)):
        if r != c:
            mismatch_index = idx
            break
    if mismatch_index is None and len(ref_actions) != len(cand_actions):
        mismatch_index = min(len(ref_actions), len(cand_actions))

    if mismatch_index is None:
        print("first_mismatch_index=None")
        return

    print(f"first_mismatch_index={mismatch_index}")
    ref_val = ref_actions[mismatch_index] if mismatch_index < len(ref_actions) else "<missing>"
    cand_val = cand_actions[mismatch_index] if mismatch_index < len(cand_actions) else "<missing>"
    print(f"reference_value={ref_val}")
    print(f"candidate_value={cand_val}")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
