"""Auto-loaded in every Python process (including Habitat VectorEnv workers)."""

import os

# Must be set before numba / frontier_exploration are imported (numba 0.60 + numpy 1.26 unbox bugs).
os.environ["NUMBA_DISABLE_JIT"] = "1"

import sys

vlfm_workdir = os.environ.get("VLFM_WORKDIR", "/workspace/vlfm")
if vlfm_workdir not in sys.path:
    sys.path.insert(0, vlfm_workdir)

try:
    import vlfm.utils.frontier_numba_patch  # noqa: F401
except Exception:
    pass
