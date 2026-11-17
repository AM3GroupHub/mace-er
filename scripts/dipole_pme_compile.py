#!/usr/bin/env python
"""Compile (and cache) the Warp modules the multipole PME route launches, with timings.

nvalchemiops 0.5.0 generates one CUDA module per spline order, multipole order
and dtype with the order³ stencil unrolled, and NVRTC needs minutes for each
(mace_lr/lr/multipole_pme.py, "Compile time"). The kernel cache keeps them
(``~/.cache/warp/<version>``), so this runs once per machine, version and
setting::

    python -u scripts/dipole_pme_compile.py --device cuda --dtype float64 --order 6

1. compiles the two per-order modules (spread and its backward, l = 1) in
   parallel threads and prints each one's wall time;
2. runs one forward, one backward (forces) and one double backward (a force
   loss) of a 12-atom system, timing the first call (anything still to
   compile) and the second (the run time).
"""

from __future__ import annotations

# isort: off
import mace  # noqa: F401  -- sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; must stay first

# isort: on
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import warp as wp
import warp._src.context as warp_context

from mace_lr.lr.multipole_pme import PER_ORDER_PREFIX, multipole_pme


def stamp(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def compile_modules(names: list[str], device: str, workers: int) -> None:
    modules = [warp_context.user_modules[name] for name in names]
    wp_device = wp.get_device(device)

    def load(module):
        t0 = time.perf_counter()
        module.load(wp_device)
        return module.name, time.perf_counter() - t0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, seconds in pool.map(load, modules):
            stamp(f"compiled {name.removeprefix(PER_ORDER_PREFIX)} in {seconds:.0f} s")


def pipeline(device: torch.device, dtype: torch.dtype, order: int) -> float:
    gen = torch.Generator().manual_seed(0)
    cell = torch.tensor([[10.0, 0, 0], [1.5, 9.0, 0], [0.8, -1.2, 11.0]], dtype=dtype)
    pos = (torch.rand(12, 3, generator=gen, dtype=dtype) @ cell).to(device)
    q = torch.randn(12, generator=gen, dtype=dtype).to(device)
    u = (0.3 * torch.randn(12, 3, generator=gen, dtype=dtype)).to(device)
    cell = cell.to(device)
    batch = torch.zeros(12, dtype=torch.int32, device=device)
    kappa = torch.full((12,), 0.05, dtype=dtype, device=device, requires_grad=True)
    times = {}

    t0 = time.perf_counter()
    p = pos.clone().requires_grad_(True)
    out = multipole_pme(p, q, u, cell[None], batch, 0.5, (40, 40, 44), order)
    energy = out.energy.sum() - 0.5 * (kappa * out.potential**2).sum()
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    times["forward"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    (grad,) = torch.autograd.grad(energy, p, create_graph=True)
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    times["backward"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    (grad * grad).sum().backward()
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    times["double backward"] = time.perf_counter() - t0
    stamp(", ".join(f"{k} {v:.2f} s" for k, v in times.items()))
    return sum(times.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float64", choices=("float32", "float64"))
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; refusing to fall back to the CPU")
        return 2
    dtype = getattr(torch, args.dtype)
    tag = "fp64" if dtype is torch.float64 else "fp32"
    names = [
        f"{PER_ORDER_PREFIX}batch_spread_order{args.order}_l1_{tag}",
        f"{PER_ORDER_PREFIX}batch_spread_backward_order{args.order}_l1_{tag}",
    ]
    stamp(f"warp {wp.config.version}, cache {wp.config.kernel_cache_dir}")
    for name in names:
        options = warp_context.user_modules[name].options
        stamp(
            f"{name.removeprefix(PER_ORDER_PREFIX)}: enable_backward="
            f"{options.get('enable_backward')}"
        )
    compile_modules(names, args.device, args.workers)
    stamp("first call (compiles whatever is left)")
    pipeline(device, dtype, args.order)
    stamp("second call (run time)")
    pipeline(device, dtype, args.order)
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
