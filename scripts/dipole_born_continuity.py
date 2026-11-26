#!/usr/bin/env python
"""Whether the charge part of the Born tensor stays continuous when atoms cross the cell boundary (docs/multipoles.md).

::

    python -u scripts/dipole_born_continuity.py --model uiu-aniso-frozen.model \\
        --start prod300-s1/checkpoint.xyz --steps 4000 --out continuity.npz

Continues a stored NVT run from ``--start`` (positions and velocities, as the
MD script writes them) with the MD script's thermostat (ASE ``MelchionnaNPT``,
``pfactor=None``, ``ttime`` 10 fs, Δt 0.25 fs, 300 K) and, at every step,
takes one backward of the raw charges through the explicit-edge forward,
``g_e = ∂q~_rcv/∂d_e`` with ``d_e = r_rcv − r_snd`` at the minimum image, and
builds three charge parts of the Born tensor from it:

* ``moment``: ``∂P/∂r``, ``Z_i = q_i I − Σ_{snd=i} d_e ⊗ g_e`` (mace-lr's ``Z_q_moment``);
* ``pair``: ``Z_i = q_i I + ½ Σ_{rcv=i} d_e ⊗ g_e − ½ Σ_{snd=i} d_e ⊗ g_e``
  (qNEP's Eq. 28, mace-lr's ``Z_q_pair`` and default ``Z_q``);
* ``absolute``, the control: the moment form with the difference of the
  positions as held, ``r_rcv − r_snd``, in place of ``d_e``. It is ``∂P/∂r``
  on absolute positions and must jump when an atom is wrapped.

ASE does not wrap positions during MD, so every step is evaluated on the
positions folded into the cell, as a wrapping MD code holds them; a crossing
is a change of an atom's lattice image between consecutive steps. The moment
and pair forms are evaluated on the unfolded positions as well: they read
minimum-image vectors only, so the two must agree to round-off.

``--out`` (npz) holds, per step: ``crossed`` ``(steps, N)``, the atoms whose
image changed since the previous step; per form ``F``, ``dZ_F`` ``(steps,
N)``, the largest component change of each atom's tensor since the previous
step, and ``J_F`` ``(steps, 3)``, the current ``Σ_i Z_i v_i`` (e·Å/fs);
``fold_moment`` and ``fold_pair`` ``(steps,)``, the largest difference
between folded and unfolded positions; and ``Z_F`` ``(steps, K, 3, 3)`` with
``tracked`` ``(K,)``, the full tensors of the ``K`` atoms that crossed most.
"""

from __future__ import annotations

# isort: off
import mace  # noqa: F401  -- sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; must stay first

# isort: on
import argparse
import sys
import time

import ase.io
import numpy as np
import torch
from ase import units
from ase.md.melchionna import MelchionnaNPT

FORMS = ("moment", "pair", "absolute")


def charge_parts(model, atoms, charges, device, dtype) -> dict[str, torch.Tensor]:
    """The three charge parts ``(N, 3, 3)`` of ``atoms`` as its positions are held."""
    from mace_lr.io import data_loader

    batch = next(iter(data_loader(model, [atoms], batch_size=1))).to(device)
    pos = batch["positions"].to(dtype)
    edge_index = batch["edge_index"]
    snd, rcv = edge_index[0], edge_index[1]
    held = (pos[rcv] - pos[snd]).detach()
    vec = (held + batch["shifts"].to(dtype)).detach().requires_grad_(True)
    out = model.forward_graph(batch["node_attrs"].to(dtype), edge_index, vec, head=0)
    (g,) = torch.autograd.grad(out["charges_raw"].sum(), vec)
    q = torch.as_tensor(charges, dtype=dtype, device=device)
    eye = q[:, None, None] * torch.eye(3, dtype=dtype, device=device)
    outer = vec.detach()[:, :, None] * g[:, None, :]
    return {
        "moment": eye.clone().index_add_(0, snd, -outer),
        "pair": eye.clone()
        .index_add_(0, rcv, 0.5 * outer)
        .index_add_(0, snd, -0.5 * outer),
        "absolute": eye.clone().index_add_(0, snd, -(held[:, :, None] * g[:, None, :])),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--start", required=True, help="xyz with positions and velocities")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--dt", type=float, default=0.25, help="fs")
    p.add_argument("--ttime", type=float, default=10.0, help="fs")
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--track", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--default-dtype", default="float32")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from mace_lr.ase import LongRangeCalculator
    from mace_lr.cueq import is_cueq

    calc = LongRangeCalculator(
        model_paths=args.model, device=args.device, default_dtype=args.default_dtype
    )
    model = calc.models[0]
    dtype = next(model.parameters()).dtype
    atoms = ase.io.read(args.start)
    atoms.calc = calc
    n = len(atoms)
    print(
        f"{n} atoms, cell {atoms.cell.lengths().round(4)}, T {atoms.get_temperature():.1f} K, "
        f"cueq {is_cueq(model)}, {dtype}",
        flush=True,
    )
    inv = np.linalg.inv(atoms.cell.array)

    rec = {"crossed": [], "fold_moment": [], "fold_pair": []}
    for form in FORMS:
        rec[f"dZ_{form}"], rec[f"J_{form}"], rec[f"Z_{form}"] = [], [], []
    state = {"image": None, "previous": None}

    def record() -> None:
        image = np.floor(atoms.positions @ inv).astype(np.int64)
        crossed = (
            np.zeros(n, bool)
            if state["image"] is None
            else (image != state["image"]).any(axis=1)
        )
        state["image"] = image
        charges = calc.results["charges"]
        folded = atoms.copy()
        folded.wrap()
        parts = charge_parts(model, folded, charges, args.device, dtype)
        plain = charge_parts(model, atoms, charges, args.device, dtype)
        v = torch.as_tensor(
            atoms.get_velocities() * units.fs, dtype=dtype, device=args.device
        )
        now = {
            form: z.detach().cpu().numpy().astype(np.float64)
            for form, z in parts.items()
        }
        for form in ("moment", "pair"):
            diff = (plain[form] - parts[form]).abs().max()
            rec[f"fold_{form}"].append(float(diff))
        for form in FORMS:
            j = torch.einsum("iab,ib->a", parts[form], v)
            rec[f"J_{form}"].append(j.detach().cpu().numpy().astype(np.float64))
            before = state["previous"]
            change = (
                np.zeros(n)
                if before is None
                else np.abs(now[form] - before[form]).reshape(n, 9).max(axis=1)
            )
            rec[f"dZ_{form}"].append(change)
            rec[f"Z_{form}"].append(now[form])
        rec["crossed"].append(crossed)
        state["previous"] = now

    dyn = MelchionnaNPT(
        atoms,
        args.dt * units.fs,
        temperature_K=args.temperature,
        ttime=args.ttime * units.fs,
        pfactor=None,
        externalstress=0.0,
    )
    dyn.attach(record, interval=1)
    t0 = time.perf_counter()
    dyn.run(args.steps - 1)  # the observer's initial call is the first step
    print(
        f"{args.steps} steps in {time.perf_counter() - t0:.0f} s, T {atoms.get_temperature():.1f} K",
        flush=True,
    )

    crossed = np.array(rec["crossed"])
    tracked = np.argsort(-crossed.sum(0), kind="stable")[: args.track]
    out = {
        "crossed": crossed,
        "tracked": tracked,
        "fold_moment": np.array(rec["fold_moment"]),
        "fold_pair": np.array(rec["fold_pair"]),
        "dt_fs": args.dt,
        "cell": atoms.cell.array,
        "numbers": atoms.numbers,
    }
    for form in FORMS:
        out[f"dZ_{form}"] = np.array(rec[f"dZ_{form}"], dtype=np.float32)
        out[f"J_{form}"] = np.array(rec[f"J_{form}"])
        out[f"Z_{form}"] = np.array(rec[f"Z_{form}"])[:, tracked]
    np.savez_compressed(args.out, **out)

    steps_with = crossed.any(axis=1)
    steps_with[0] = False
    print(
        f"crossings: {int(crossed.sum())} atom-steps in {int(steps_with.sum())} of {args.steps} steps; "
        f"folded against unfolded: moment {out['fold_moment'].max():.2e}, pair {out['fold_pair'].max():.2e} e"
    )
    for form in FORMS:
        top = out[f"dZ_{form}"].max(axis=1)[1:]
        parts = []
        for label, sel in (
            ("with a crossing", steps_with[1:]),
            ("without", ~steps_with[1:]),
        ):
            x = top[sel]
            parts.append(
                f"{label}: median {np.median(x):.2e} max {x.max():.2e}"
                if x.size
                else f"{label}: none"
            )
        print(
            f"{form:9s} largest per-step change of any atom's Z (e), steps "
            + "; ".join(parts)
        )
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
