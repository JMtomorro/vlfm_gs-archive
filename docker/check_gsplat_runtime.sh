#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${VLFM_PYTHON:-python}"

"${PYTHON_BIN}" - <<'PY'
import importlib
import sys

def line(key, value):
    print(f"{key}: {value}")

try:
    import torch
except Exception as exc:
    print(f"[gsplat-runtime] torch import failed: {exc}")
    sys.exit(1)

line("torch_version", torch.__version__)
line("cuda_available", torch.cuda.is_available())
line("torch_cuda", getattr(torch.version, "cuda", None))

for name in ["gsplat", "gsplat.rendering", "habitat", "habitat_baselines"]:
    try:
        mod = importlib.import_module(name)
        line(f"{name}_ok", True)
        line(f"{name}_file", getattr(mod, "__file__", "<builtin>"))
    except Exception as exc:
        line(f"{name}_ok", False)
        line(f"{name}_error", exc)

try:
    from gsplat import rasterization
    line("gsplat_rasterization_ok", callable(rasterization))
except Exception as exc:
    line("gsplat_rasterization_ok", False)
    line("gsplat_rasterization_error", exc)
else:
    try:
        device = torch.device("cuda")
        means = torch.tensor([[0.0, 0.0, 3.0]], device=device, dtype=torch.float32)
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
        scales = torch.tensor([[0.1, 0.1, 0.1]], device=device, dtype=torch.float32)
        opacities = torch.tensor([1.0], device=device, dtype=torch.float32)
        colors = torch.tensor([[1.0, 0.0, 0.0]], device=device, dtype=torch.float32)
        viewmats = torch.eye(4, device=device, dtype=torch.float32)[None]
        Ks = torch.tensor(
            [[[300.0, 0.0, 64.0], [0.0, 300.0, 64.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=torch.float32,
        )
        renders, alphas, _meta = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats,
            Ks=Ks,
            width=128,
            height=128,
        )
        torch.cuda.synchronize()
        line("gsplat_rasterization_smoke_ok", True)
        line("gsplat_render_shape", tuple(renders.shape))
        line("gsplat_alpha_mean", float(alphas.mean().detach().cpu()))
    except Exception as exc:
        line("gsplat_rasterization_smoke_ok", False)
        line("gsplat_rasterization_smoke_error", exc)
PY
