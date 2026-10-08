#!/usr/bin/env python
"""Phase A timing probe: seconds per training step for the Phase A arms.

Builds the Phase A models exactly as ``mace_lr_run_train`` would (64 channels,
max_L 1, correlation 3, max_ell 3, r_max 6, ZBL pair repulsion, Agnesi
transform; one or two interaction layers; plain ScaleShiftMACE or MACELR with
the ``copy_readouts`` / ``mlp`` charge head) and times one optimiser step of
the weighted energy+force loss on batches of four 192-atom water frames from
``data/train_589.xyz`` -- float64 (the queue's dtype) and float32 (for the
engine budget in Phase C). Also records the inference cost (energy + forces)
of a single frame. Writes ``results/time_step.json`` and prints a table.

The numbers size the queue in ``run_queue.sh`` (148 steps/epoch x 600 epochs)
and are copied into ``RESULTS.md``.
"""

from __future__ import annotations

# isort: off
import mace_lr  # noqa: F401  -- must come first: `import mace` sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD for e3nn

# isort: on
import argparse
import json
import os
import time

import ase.io
import numpy as np
import torch
from e3nn import o3
from mace import data, modules
from mace.tools import AtomicNumberTable, torch_geometric

from mace_lr.model import MACELR

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "data", "train_589.xyz")
LR_COPY = {
    "charge_net": {"type": "copy_readouts", "charge_scale": 0.1},
    "reciprocal": {
        "alpha": 0.4,
        "method": "pme",
        "mesh_dimensions": [10, 10, 10],
        "spline_order": 6,
    },
}
LR_MLP = {
    **LR_COPY,
    "charge_net": {"type": "mlp", "neuron": [64, 64], "charge_scale": 0.1},
}
ARMS = {
    "w1_sr": (1, None),
    "w1_lr": (1, LR_COPY),
    "w1_lrmlp": (1, LR_MLP),
    "w2_sr": (2, None),
    "w2_lr": (2, LR_COPY),
}


def config(num_interactions: int, z_table, e0, avg_num_neighbors: float) -> dict:
    """What ``configure_model`` derives from the Phase A flags (model_script_utils.py)."""
    hidden = o3.Irreps((64 * o3.Irreps.spherical_harmonics(1)).sort().irreps.simplify())
    return dict(
        r_max=6.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=3,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=num_interactions,
        num_elements=len(z_table),
        hidden_irreps=hidden,
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=e0,
        avg_num_neighbors=avg_num_neighbors,
        atomic_numbers=z_table.zs,
        correlation=3,
        gate=modules.gate_dict["silu"],
        radial_MLP=[64, 64, 64],
        radial_type="bessel",
        heads=["Default"],
        pair_repulsion=True,
        distance_transform="Agnesi",
        atomic_inter_scale=[1.0],
        atomic_inter_shift=[0.0],
    )


def build(arm: str, z_table, e0, avg_num_neighbors: float, device, dtype):
    torch.manual_seed(1)
    layers, lr = ARMS[arm]
    cfg = config(layers, z_table, e0, avg_num_neighbors)
    model = MACELR(lr_arguments=lr, **cfg) if lr else modules.ScaleShiftMACE(**cfg)
    return model.to(device=device, dtype=dtype)


def loader(frames, z_table, batch_size, heads):
    keyspec = data.KeySpecification.from_defaults()
    configs = [
        data.config_from_atoms(a, key_specification=keyspec, head_name="Default")
        for a in frames
    ]
    return torch_geometric.dataloader.DataLoader(
        dataset=[
            data.AtomicData.from_config(c, z_table=z_table, cutoff=6.0, heads=heads)
            for c in configs
        ],
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )


def weighted_loss(out, batch, energy_weight=1.0, forces_weight=100.0):
    n = batch.ptr[1:] - batch.ptr[:-1]
    e = ((out["energy"] - batch.energy) / n).pow(2).mean()
    f = (out["forces"] - batch.forces).pow(2).mean()
    return energy_weight * e + forces_weight * f


def time_training(model, batches, device, warmup=3, steps=10):
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    times = []
    for i in range(warmup + steps):
        batch = batches[i % len(batches)].to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = model(batch.to_dict(), training=True, compute_force=True)
        loss = weighted_loss(out, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return float(np.median(times)), float(np.min(times))


def time_inference(model, batch, device, warmup=3, steps=20):
    model.eval()
    times = []
    for i in range(warmup + steps):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(batch.to_dict(), compute_force=True)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--arms", nargs="*", default=list(ARMS))
    parser.add_argument("--dtypes", nargs="*", default=["float64", "float32"])
    parser.add_argument(
        "--out", default=os.path.join(HERE, "results", "time_step.json")
    )
    args = parser.parse_args(argv)

    frames = ase.io.read(TRAIN, index=f":{args.frames}")
    z_table = AtomicNumberTable([1, 8])
    e0 = np.array(
        [[-0.5, -5.0]]
    )  # placeholders; the scale of E0 does not change the timing
    results = {"device": args.device, "batch_size": args.batch_size, "arms": {}}
    if args.device == "cuda":
        results["gpu"] = torch.cuda.get_device_name(0)
    for dtype_name in args.dtypes:
        dtype = getattr(torch, dtype_name)
        torch.set_default_dtype(dtype)
        batches = list(loader(frames, z_table, args.batch_size, ["Default"]))
        single = next(iter(loader(frames[:1], z_table, 1, ["Default"])))
        avg_nn = float(modules.compute_avg_num_neighbors(batches))
        for arm in args.arms:
            model = build(arm, z_table, e0, avg_nn, args.device, dtype)
            n_params = sum(p.numel() for p in model.parameters())
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            med, best = time_training(model, batches, args.device)
            inf = time_inference(model, single.to(args.device), args.device)
            row = {
                "params": n_params,
                "step_s_median": med,
                "step_s_min": best,
                "inference_single_frame_ms": inf * 1e3,
                "epoch_s_at_148_steps": med * 148,
                "hours_for_600_epochs": med * 148 * 600 / 3600,
            }
            if args.device == "cuda":
                row["peak_memory_GiB"] = torch.cuda.max_memory_allocated() / 2**30
            results["arms"][f"{arm}/{dtype_name}"] = row
            print(
                f"{arm:9s} {dtype_name:8s} params {n_params:8d}  step {med * 1e3:8.1f} ms  "
                f"infer {inf * 1e3:6.1f} ms  600 epochs {row['hours_for_600_epochs']:6.1f} h"
                + (
                    f"  peak {row['peak_memory_GiB']:.2f} GiB"
                    if "peak_memory_GiB" in row
                    else ""
                )
            )
            del model
            if args.device == "cuda":
                torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
