#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${VLFM_PYTHON:-python}"

"${PYTHON_BIN}" - <<'PY'
import importlib
import sys

report = {}

try:
    import torch

    report["torch_version"] = torch.__version__
    report["cuda_available"] = bool(torch.cuda.is_available())
    report["cuda_version"] = getattr(torch.version, "cuda", None)
except Exception as exc:
    print(f"[gsplat-check] torch import failed: {exc}")
    sys.exit(1)

for name in ["gsplat", "gsplat.rendering", "diff_gaussian_rasterization"]:
    try:
        mod = importlib.import_module(name)
        report[f"{name}_ok"] = True
        report[f"{name}_file"] = getattr(mod, "__file__", "<builtin>")
    except Exception as exc:
        report[f"{name}_ok"] = False
        report[f"{name}_error"] = str(exc)

print("[gsplat-check] environment")
for key in sorted(report):
    print(f"{key}: {report[key]}")

if not report.get("gsplat_ok", False):
    sys.exit(2)
PY
