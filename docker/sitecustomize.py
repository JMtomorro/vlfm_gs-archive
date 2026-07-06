"""Auto-loaded in every Python process (including Habitat VectorEnv workers)."""

import os

# Must be set before numba / frontier_exploration are imported (numba 0.60 + numpy 1.26 unbox bugs).
os.environ["NUMBA_DISABLE_JIT"] = "1"

import sys

if "/workspace/vlfm" not in sys.path:
    sys.path.insert(0, "/workspace/vlfm")

try:
    import vlfm.utils.frontier_numba_patch  # noqa: F401
except Exception:
    pass
