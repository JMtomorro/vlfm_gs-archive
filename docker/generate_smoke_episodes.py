#!/usr/bin/env python3
"""Build minival smoke episodes (2) from ObjectNav v2 val content shard."""
import gzip
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(
    REPO,
    "../../habitat-lab/data/datasets/objectnav/hm3d/v2/val/content/y9hTuugGdiq.json.gz",
)
OUT_DIR = os.path.join(REPO, "data/smoke_episodes/hm3d")
OUT = os.path.join(OUT_DIR, "minival_smoke.json.gz")


def main() -> None:
    src = os.path.normpath(SRC)
    if not os.path.isfile(src):
        raise SystemExit(f"Missing source episodes: {src}")

    os.makedirs(OUT_DIR, exist_ok=True)
    with gzip.open(src, "rt") as f:
        data = json.load(f)

    # Keep official v2 scene_id (hm3d_v0.2/val/...); val/00808 -> minival/00808 via relative symlink.
    data["episodes"] = data["episodes"][:2]

    with gzip.open(OUT, "wt") as f:
        json.dump(data, f)

    print(f"Wrote {OUT} ({len(data['episodes'])} episodes)")
    print(f"scene_id: {data['episodes'][0]['scene_id']}")


if __name__ == "__main__":
    main()
