#!/usr/bin/env python
"""NVT water MD with a multipole model, recording what IR and Raman spectra need.

The protocol is that of ``MD_simulations/water/md_MACE.py`` in the paper's
repository (extended_les_fit): the box scaled to the experimental density of the temperature, a BFGS relaxation to
``fmax`` 0.03 eV/Å, Maxwell-Boltzmann velocities, ASE's Nosé-Hoover ``NPT`` (``MelchionnaNPT``)
with ``pfactor=None`` (``ttime`` 10 fs, Δt 0.25 fs), 20 ps of equilibration
and then production, recording every step::

    python -u scripts/dipole_water_md.py --model uiu-aniso-frozen.model \\
        --init train-H2O_RPBE-D3.xyz --temperature 300 --out md300 --steps 400000

Per production frame (every step) it records, in ``prod_<first frame>.npz`` chunks:

* ``J_q`` (e·Å/fs): the charge part of ``Σ_i Z_i v_i`` with the local
  ``∂P/∂r`` Born tensor (``born_charges_reference(form="moment")``),
  ``J_q = Σ_i q_i v_i − Σ_e r_e (g_e · v_snd)`` with
  ``g_e = ∂ Σ_j q̃_j / ∂ r_e`` from one backward of the raw charges through
  the model's explicit-edge forward (``r_e = r_rcv − r_snd``; a raw charge
  depends on the edges it receives). Exact for a receptive field of one
  ``r_max`` (one interaction layer), which is refused otherwise. Induced
  charges, whose flow is not local, are refused too (``-uiqiu``).
* ``J_q_pair``: the same with ``main``'s pair form, ``Σ_i q_i v_i +
  ½ Σ_e r_e (g_e · (v_rcv − v_snd))``, for comparison.
* ``P_u`` (e·Å): ``Σ_i (u_i + Δu_i)``, single-valued and smooth, so its time
  derivative is the dipole part of the current, ``Σ_i Z_u,i v_i`` (taken by
  the spectra script).
* ``alpha_sum`` (e·Å²/V, 9 numbers): ``Σ_i α_i``; ``chi``: ``Σ tr α_i/3/(ε0 V)``,
  from which ε_e = ε∞/(1 + χ) and the frame's α = ε_e k_e Σ α_i follow
  (zero for a model without induced dipoles, such as ``-u`` or ``-uQ``).
* ``epot`` (eV) and ``temperature`` (K).

``--check-current K`` compares, on the first K production frames, ``J_q``
with ``Σ Z_q v`` from ``born_charges_multipole`` and stores the exact
``Σ Z_u v`` and ``Σ Z v``, so that the central difference of ``P_u`` and the
whole current can be checked.
A checkpoint (positions, velocities, frames done) is written with every chunk; a
rerun with the same ``--out`` resumes from it with a fresh thermostat.
"""

from __future__ import annotations

# isort: off
import mace  # noqa: F401  -- sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; must stay first

# isort: on
import argparse
import json
import sys
import time
from pathlib import Path

import ase.io
import numpy as np
import torch
from ase import units
from ase.md.melchionna import MelchionnaNPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet
from ase.neighborlist import neighbor_list
from ase.optimize import BFGS

KE = 14.399645351950541  # eV Å / e^2
EPS0 = 1.0 / (4.0 * np.pi * KE)
AMU_G = 1.66053906660  # g/cm^3 per amu/Å^3
#: Experimental density of liquid water at each temperature (K), g/cm^3
DENSITY = {280: 0.9999, 300: 0.9965, 320: 0.9894, 340: 0.9796, 360: 0.9674}


def charge_current(
    model, atoms, charges, velocities, device, dtype
) -> tuple[np.ndarray, np.ndarray]:
    """``Σ_i Z_q,i v_i`` (e·Å/fs) for velocities in Å/fs, in the moment and the pair
    form; see the module docstring. The graph is the calculator's own (on the
    GPU when it runs there), else MACE's host batch."""
    from mace_er.io import data_loader

    if hasattr(atoms.calc, "_atoms_to_batch"):
        batch = atoms.calc._atoms_to_batch(atoms)
    else:
        batch = next(iter(data_loader(model, [atoms], batch_size=1))).to(device)
    pos = batch["positions"].to(dtype)
    edge_index = batch["edge_index"]
    vec = (pos[edge_index[1]] - pos[edge_index[0]] + batch["shifts"].to(dtype)).detach()
    vec.requires_grad_(True)
    out = model.forward_graph(batch["node_attrs"].to(dtype), edge_index, vec, head=0)
    (grad,) = torch.autograd.grad(out["charges_raw"].sum(), vec)
    v = torch.as_tensor(velocities, dtype=dtype, device=device)
    q = torch.as_tensor(charges, dtype=dtype, device=device)
    vec = vec.detach()
    sent = (grad * v[edge_index[0]]).sum(-1, keepdim=True)
    received = (grad * v[edge_index[1]]).sum(-1, keepdim=True)
    own = (q[:, None] * v).sum(0)
    moment = own - (vec * sent).sum(0)
    pair = own + 0.5 * (vec * (received - sent)).sum(0)
    return tuple(j.detach().cpu().numpy().astype(np.float64) for j in (moment, pair))


class LeftPhysicalRegion(RuntimeError):
    """The model took the system somewhere it has no business: atoms on top of each other, or heat."""


def guard(atoms, max_temperature: float, min_distance: float = 0.6) -> None:
    """Raise :class:`LeftPhysicalRegion` on a pair closer than ``min_distance`` Å or a runaway temperature.

    An energy with a hole (a well the training data never saw, e.g. at short
    range) otherwise keeps the run going on garbage until its time is up.
    """
    close = neighbor_list("d", atoms, min_distance)
    if len(close):
        raise LeftPhysicalRegion(f"two atoms {close.min():.3f} Å apart")
    t = atoms.get_temperature()
    if not np.isfinite(t) or t > max_temperature:
        raise LeftPhysicalRegion(f"temperature {t:.0f} K")


def density(atoms) -> float:
    return atoms.get_masses().sum() / atoms.get_volume() * AMU_G


class Recorder:
    """Collects the per-frame arrays and writes them in chunks, with a checkpoint.

    Frame ``k`` is the state after ``k`` production steps; frame 0 is the
    equilibrated state, which ASE hands its observers before the first step.
    ``first`` frames are already on disk when resuming, and the resumed
    dynamics' initial call (that same state again) is skipped.
    """

    KEYS = (
        "frame",
        "J_q",
        "J_q_pair",
        "P_u",
        "alpha_sum",
        "chi",
        "epot",
        "temperature",
    )

    def __init__(self, out: Path, model, device, dtype, first: int, chunk: int):
        self.out, self.model, self.device, self.dtype = out, model, device, dtype
        self.frame, self.chunk, self.start = first, chunk, first
        self.skip = first > 0
        self.rows = {k: [] for k in self.KEYS}
        self.check: dict[str, list] = {
            "frame": [],
            "J_u_exact": [],
            "J_exact": [],
            "J_q": [],
        }
        self.check_left = 0
        self.t0 = time.perf_counter()

    def __call__(self, atoms) -> None:
        if self.skip:
            self.skip = False
            return
        res = atoms.calc.results
        v = atoms.get_velocities() * units.fs  # Å/fs
        j_q, j_q_pair = charge_current(
            self.model, atoms, res["charges"], v, self.device, self.dtype
        )
        p_u = np.asarray(res["dipoles"]).sum(0)
        if "induced_dipoles" in res:
            p_u = p_u + np.asarray(res["induced_dipoles"]).sum(0)
        # a model without induced dipoles (-u, -uQ) has no polarizability: α = 0
        alpha = np.asarray(res.get("atomic_polarizability", np.zeros(len(atoms))))
        if alpha.size == 9 * len(atoms):
            alpha = alpha.reshape(len(atoms), 3, 3)
        else:
            alpha = alpha.reshape(-1)[:, None, None] * np.eye(3)
        chi = np.einsum("icc->", alpha) / 3.0 / atoms.get_volume() / EPS0
        values = (
            self.frame,
            j_q,
            j_q_pair,
            p_u,
            alpha.sum(0).reshape(9),
            chi,
            float(res["energy"]),
            atoms.get_temperature(),
        )
        for key, value in zip(self.KEYS, values, strict=True):
            self.rows[key].append(value)
        if self.check_left > 0:
            self.check_left -= 1
            self._check(atoms, v, j_q, j_q_pair)
        self.frame += 1
        if self.frame % self.chunk == 0:
            self.flush(atoms)

    def _check(self, atoms, v, j_q, j_q_pair) -> None:
        from mace_er.model.born import born_charges_multipole

        # raw tensors from the per-atom Jacobian: a check independent of the
        # edge assembly the current uses, and of the sum rule's mean removal
        z = born_charges_multipole(
            self.model, atoms, method="jacobian", sum_rule=False, form="moment"
        )
        self.check["frame"].append(self.frame)
        self.check["J_u_exact"].append(np.einsum("iab,ib->a", z["Z_u"], v))
        self.check["J_exact"].append(np.einsum("iab,ib->a", z["Z"], v))
        self.check["J_q"].append(j_q)
        errors = []
        for current, key in ((j_q, "Z_q"), (j_q_pair, "Z_q_pair")):
            exact = np.einsum("iab,ib->a", z[key], v)
            errors.append(
                np.abs(current - exact).max() / max(np.abs(exact).max(), 1e-30)
            )
        print(
            f"check frame {self.frame}: |J_q - Σ Z_q v| / |Σ Z_q v| = {errors[0]:.2e}, "
            f"pair form {errors[1]:.2e}",
            flush=True,
        )

    def flush(self, atoms) -> None:
        """Write the frames since the last flush, then a checkpoint of the current state."""
        if self.rows["frame"]:
            arrays = {k: np.asarray(v) for k, v in self.rows.items()}
            np.savez(self.out / f"prod_{self.start:08d}.npz", **arrays)
            self.rows = {k: [] for k in self.KEYS}
            per = 1e3 * (time.perf_counter() - self.t0) / (self.frame - self.start)
            print(
                f"frame {self.frame}: {per:.1f} ms/step, T {atoms.get_temperature():.1f} K",
                flush=True,
            )
        if self.check["frame"]:
            np.savez(
                self.out / "current_check.npz",
                **{k: np.asarray(v) for k, v in self.check.items()},
            )
        checkpoint(self.out, atoms, "prod", self.frame)
        self.start, self.t0 = self.frame, time.perf_counter()


def checkpoint(out: Path, atoms, phase: str, step: int) -> None:
    snap = atoms.copy()
    snap.set_velocities(atoms.get_velocities())
    snap.info.update(phase=phase, step=step)
    tmp = out / "checkpoint.tmp.xyz"
    ase.io.write(tmp, snap, format="extxyz")
    tmp.replace(out / "checkpoint.xyz")


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--init", required=True, help="starting structure; its first frame is used"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument(
        "--density",
        type=float,
        default=None,
        help="g/cm^3; default the experimental density at the temperature, 0 keeps the box",
    )
    parser.add_argument("--dt", type=float, default=0.25, help="fs")
    parser.add_argument("--ttime", type=float, default=10.0, help="fs")
    parser.add_argument("--fmax", type=float, default=0.03)
    parser.add_argument(
        "--relax-steps", type=int, default=2000, help="BFGS step cap; 0 skips it"
    )
    parser.add_argument("--equil-steps", type=int, default=80000)
    parser.add_argument("--steps", type=int, default=400000, help="production frames")
    parser.add_argument("--chunk", type=int, default=10000)
    parser.add_argument("--check-current", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--default_dtype", default="float32")
    parser.add_argument(
        "--max-temperature-factor",
        type=float,
        default=3.0,
        help="stop when T exceeds this times the target (checked every 100 steps)",
    )
    parser.add_argument(
        "--production",
        choices=("nvt", "nve"),
        default="nvt",
        help="nve: velocity Verlet, to check energy conservation",
    )
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available; refusing to fall back to the CPU")
        return 2

    from mace_er.ase import LongRangeCalculator
    from mace_er.io import load_model
    from mace_er.model.locality import receptive_hops

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, device=args.device)
    calc = LongRangeCalculator(
        models=[model], device=args.device, default_dtype=args.default_dtype
    )
    model = calc.models[0]
    dtype = next(model.parameters()).dtype
    if receptive_hops(model) != 1:
        print(
            "the charge current needs a receptive field of one r_max (one interaction layer)"
        )
        return 2
    if model.lr_settings.induced_charge is not None:
        print(
            "induced charges depend on every atom through Φ; their current is not recorded"
        )
        return 2
    (out / "settings.json").write_text(json.dumps(vars(args), indent=1))

    ckpt = out / "checkpoint.xyz"
    if ckpt.exists():
        atoms = ase.io.read(ckpt)
        phase, step = atoms.info["phase"], int(atoms.info["step"])
        print(f"resuming from {ckpt}: {phase}, step {step}", flush=True)
    else:
        atoms = ase.io.read(args.init, index=0)
        rho = (
            DENSITY.get(int(args.temperature)) if args.density is None else args.density
        )
        if rho:
            scale = (density(atoms) / rho) ** (1.0 / 3.0)
            atoms.set_cell(atoms.get_cell() * scale, scale_atoms=True)
        print(
            f"{len(atoms)} atoms, density {density(atoms):.4f} g/cm^3, "
            f"cell {atoms.cell.lengths().round(4)}",
            flush=True,
        )
        atoms.calc = calc
        if args.relax_steps > 0:
            BFGS(atoms, logfile=str(out / "relax.log")).run(
                fmax=args.fmax, steps=args.relax_steps
            )
        ase.io.write(out / "relaxed.xyz", atoms)
        guard(atoms, np.inf)
        MaxwellBoltzmannDistribution(
            atoms, temperature_K=args.temperature, rng=np.random.default_rng(args.seed)
        )
        phase, step = "equil", 0
    atoms.calc = calc

    def nvt():
        return MelchionnaNPT(
            atoms,
            args.dt * units.fs,
            temperature_K=args.temperature,
            ttime=args.ttime * units.fs,
            pfactor=None,
            externalstress=0.0,
        )

    max_t = args.max_temperature_factor * args.temperature
    if phase == "equil":
        dyn = nvt()
        dyn.attach(guard, interval=100, atoms=atoms, max_temperature=max_t)
        left = args.equil_steps - step
        while left > 0:
            n = min(args.chunk, left)
            t0 = time.perf_counter()
            dyn.run(n)
            step += n
            left -= n
            checkpoint(out, atoms, "equil", step)
            print(
                f"equilibration step {step}: {1e3 * (time.perf_counter() - t0) / n:.1f} ms/step, "
                f"T {atoms.get_temperature():.1f} K",
                flush=True,
            )
        ase.io.write(out / "equilibrated.xyz", atoms)
        checkpoint(out, atoms, "prod", 0)
        phase, step = "prod", 0

    recorder = Recorder(out, model, args.device, dtype, step, args.chunk)
    recorder.check_left = args.check_current if step == 0 else 0
    if args.steps > step:
        dyn = (
            nvt()
            if args.production == "nvt"
            else VelocityVerlet(atoms, args.dt * units.fs)
        )
        dyn.attach(recorder, interval=1, atoms=atoms)
        dyn.attach(guard, interval=100, atoms=atoms, max_temperature=max_t)
        # fresh: frame 0 (the observers' initial call) plus steps - 1 steps;
        # resumed: frames step .. steps - 1
        dyn.run(args.steps - step - (0 if step else 1))
        recorder.flush(atoms)
    print("done", flush=True)
    return 0


def main() -> int:
    try:
        return run()
    except LeftPhysicalRegion as err:
        print(f"stopped: {err}; the model has left the physical region", flush=True)
        return 4


if __name__ == "__main__":
    sys.exit(main())
