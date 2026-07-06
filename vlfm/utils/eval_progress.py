# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import json
import os
from typing import Optional


def write_eval_progress(
    completed: int,
    total: int,
    successes: int,
    path: Optional[str] = None,
) -> None:
    """Write eval progress for external monitors (e.g. parallel worker aggregation)."""
    filepath = path or os.environ.get("VLFM_EVAL_PROGRESS_FILE")
    if not filepath:
        return
    dirname = os.path.dirname(filepath)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(
            {"completed": completed, "total": total, "successes": successes},
            f,
        )
