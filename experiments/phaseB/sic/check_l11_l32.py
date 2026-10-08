#!/usr/bin/env python
"""Roadmap B.6 gates: the SiC model on the L11 and L32 NEMD cells.

deepmd-lr's check (``experiments/nemd/l1_filter_check``): with the trained
charge filter the bulk of both materials carries **exactly** no charge, so
the long-range term cannot build a thickness-dependent dipole across the
interface. On ``cell_L11_2x2_bath576`` (11,840 atoms, 112 Å slab) and
``cell_L32_2x2_bath576`` (33,408 atoms, 320 Å slab), TTF:

1. >= 99 % of bulk atoms (> 10 Å from the interface and from both surfaces)
   have ``q == 0.0`` exactly;
2. ``|Σ q| <= 1e-10 e``;
3. ``|Q_lower(L32) - Q_lower(L11)| <= 0.05 e`` (charge below the interface);
4. ``|E_lr| / N <= 0.05 meV``;
5. finite forces.

Evaluated with the model's filter and, for contrast, with it off (gates
apply to the filtered run). The open axis is substituted by 480 Å (L11) and
800 Å (L32). Logs peak GPU memory. Exit status 1 if a gate fails.
"""

# isort: off
import mace_lr  # noqa: F401  -- first: sets up MACE / e3nn loading

# isort: on
import argparse
import json
import os
import sys
import time

import ase.io
import numpy as np
import torch

from mace_lr.ase import LongRangeCalculator

CELLS = os.environ.get(
    "NEMD_CELLS", "/home/admin/storage/repo/deepmd-lr/experiments/nemd/cells"
)
CASES = {
    "L11": ("cell_L11_2x2_bath576.extxyz", 480.0),
    "L32": ("cell_L32_2x2_bath576.extxyz", 800.0),
}
BULK_MARGIN = 10.0


def evaluate(model_path, name, filename, open_axis, head, device, dtype, charge_filter):
    atoms = ase.io.read(os.path.join(CELLS, filename))
    keep = {"interface_z_A": float(atoms.info["interface_z_A"])}
    atoms.info = {}
    calc = LongRangeCalculator(
        model_paths=model_path,
        device=device,
        default_dtype=dtype,
        long_range={"slab_open_axis_length": open_axis},
        charge_filter=charge_filter,
        mesh_follow_cell="never",
        **({"head": head} if head else {}),
    )
    atoms.calc = calc
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    elapsed = time.perf_counter() - t0
    q = np.asarray(calc.results["charges"])
    z = atoms.positions[:, 2]
    z_if = keep["interface_z_A"]
    bulk = (
        (np.abs(z - z_if) > BULK_MARGIN)
        & (z - z.min() > BULK_MARGIN)
        & (z.max() - z > BULK_MARGIN)
    )
    row = {
        "atoms": len(atoms),
        "open_axis": open_axis,
        "energy": float(energy),
        "e_lr_per_atom_meV": float(calc.results["energy_long_range"])
        / len(atoms)
        * 1e3,
        "sum_q": float(q.sum()),
        "q_lower": float(q[z < z_if].sum()),
        "bulk_atoms": int(bulk.sum()),
        "bulk_zero_fraction": float((q[bulk] == 0.0).mean()),
        "zero_fraction": float((q == 0.0).mean()),
        "max_abs_q": float(np.abs(q).max()),
        "forces_finite": bool(np.isfinite(forces).all()),
        "seconds": elapsed,
    }
    if device == "cuda":
        row["peak_memory_GiB"] = torch.cuda.max_memory_allocated() / 2**30
    del calc
    if device == "cuda":
        torch.cuda.empty_cache()
    return row


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--head", default="dft")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--default_dtype", default="float64")
    parser.add_argument("--json", default=None)
    parser.add_argument("--cases", nargs="*", default=list(CASES))
    args = parser.parse_args(argv)
    report = {"model": args.model, "head": args.head, "filtered": {}, "unfiltered": {}}
    for label, charge_filter in (("filtered", None), ("unfiltered", False)):
        for name in args.cases:
            filename, open_axis = CASES[name]
            row = evaluate(
                args.model, name, filename, open_axis, args.head, args.device,
                args.default_dtype, charge_filter,
            )  # fmt: skip
            report[label][name] = row
            print(f"{label:10s} {name}: {json.dumps(row)}")
    f = report["filtered"]
    gates = {}
    for name, row in f.items():
        gates[f"{name}_bulk_zero>=0.99"] = row["bulk_zero_fraction"] >= 0.99
        gates[f"{name}_sum_q<=1e-10"] = abs(row["sum_q"]) <= 1e-10
        gates[f"{name}_e_lr<=0.05meV"] = abs(row["e_lr_per_atom_meV"]) <= 0.05
        gates[f"{name}_forces_finite"] = row["forces_finite"]
    if "L11" in f and "L32" in f:
        gates["Q_lower_L32_vs_L11<=0.05"] = (
            abs(f["L32"]["q_lower"] - f["L11"]["q_lower"]) <= 0.05
        )
    report["gates"] = gates
    report["pass"] = all(gates.values())
    print(json.dumps(gates, indent=2))
    print("PASS" if report["pass"] else "FAIL")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
