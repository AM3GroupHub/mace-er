#!/usr/bin/env python
"""Can nvalchemiops 0.5.0's multipole PME train the induced terms?

Run in the target env (a GPU job; warp compiles each kernel on first use)::

    python scripts/dipole_pme_check.py --device cuda --json results/dipole_step1.json

Everything is float64. ``k_e`` = 14.399645 eV·A/e²; Φ in V, E in V/A,
κ in e/V, α in e·A²/V, energies in eV.

A. Values. PME (``mace_er.lr.multipole_pme``, the fractional-coordinate
   route) against the explicit torch k-sum
   (``mace_er.lr.reference.multipole_torch``, accuracy 1e-12): the energy, Φ
   and E for orthorhombic and triclinic cells, neutral and charged, alpha 0.5
   and 0.71, at a fine mesh (h = 0.2 A) and at the training rule
   h <= 1/(2 alpha); two graphs batched against one at a time; the library's
   own ``multipole_pme_reciprocal_space`` with its k² and with ours.
B. Derivatives on the PME path, against central differences of the same PME
   function, of E_lr, U_iq (neutral and the paper's form), U_iu and their sum:
   forces, virial, the force-loss gradient d/dθ Σ(F−F*)² and the stress-loss
   gradient d/dθ Σ(W−W*)², θ = q, u, κ, α; and the same derivatives against
   the torch k-sum's (they should differ by the mesh error only).
C. The virial and forces through the public gathers (cell-coupled spread,
   ``multipole_pme_gather_potential`` / ``_field``), which do not
   differentiate the cell: the route the fractional one replaces.
D. GPU cost of the long-range part of one training step (Φ, E, U, forces with
   create_graph, force-loss backward), PME against the torch k-sum, for 64
   and 512 water-like molecules at alpha 0.71.

Prints one line per measurement and writes all of them to ``--json``. The
verdict column reads ``ok`` (relative error < 1e-6), ``close`` (< 1e-4) or
``WRONG``. The pass/fail versions are tests/test_multipole_pme.py.
"""

from __future__ import annotations

# isort: off
import mace  # noqa: F401  -- sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; must stay first

# isort: on
import argparse
import importlib.metadata as metadata
import json
import math
import sys
import time

import numpy as np
import torch

from mace_er.lr.induced import induced_charges, induced_dipoles
from mace_er.lr.multipole_pme import multipole_pme, pme_k_squared
from mace_er.lr.reference import k_cutoff_from_accuracy
from mace_er.lr.reference.multipole_torch import (
    MultipoleTerms,
    batched_multipole_reciprocal,
)
from mace_er.lr.term import follow_cell_mesh
from mace_er.units import COULOMB_CONSTANT_EV_A as KE

DT = torch.float64
ORDER = 6
SQRT_PI = math.sqrt(math.pi)
ORTHORHOMBIC = ((9.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 11.0))
TRICLINIC = ((10.0, 0.0, 0.0), (1.5, 9.0, 0.0), (0.8, -1.2, 11.0))

REPORT: dict = {"A": [], "B": [], "C": [], "D": [], "E": []}


def verdict(rel: float) -> str:
    return "ok" if rel < 1e-6 else ("close" if rel < 1e-4 else "WRONG")


def record(section: str, name: str, err: float, scale: float, **extra) -> None:
    rel = err / scale if scale > 0 else float("inf")
    REPORT[section].append(
        {
            "name": name,
            "abs": err,
            "scale": scale,
            "rel": rel,
            "verdict": verdict(rel),
            **extra,
        }
    )
    print(
        f"  [{verdict(rel):5s}] {name:58s} abs {err:9.2e}  scale {scale:9.2e}  rel {rel:9.2e}"
    )


# ------------------------------------------------------------------ systems
def multipoles(n, cell, seed, charge, device):
    rng = np.random.default_rng(seed)
    cell = torch.tensor(cell, dtype=DT, device=device)
    frac = torch.tensor(rng.uniform(0, 1, size=(n, 3)), dtype=DT, device=device)
    q = rng.normal(size=n)
    q = q - q.mean() + charge / n
    u = 0.3 * rng.normal(size=(n, 3))
    t = lambda x: torch.tensor(x, dtype=DT, device=device)  # noqa: E731
    return frac @ cell, t(q), t(u), cell


def responses(n, seed, device):
    rng = np.random.default_rng(100 + seed)
    kappa = torch.tensor(rng.uniform(0.01, 0.1, size=n), dtype=DT, device=device)
    a = torch.tensor(0.15 * rng.normal(size=(n, 3, 3)), dtype=DT, device=device)
    return kappa, a @ a.transpose(-1, -2)  # symmetric positive α, ~0.07 e·A²/V


def water(n_side, seed, device):
    """``n_side³`` water-like molecules on a jittered grid, 3.107 A apart (the
    12.429 A, 64-molecule box of the paper's data at n_side = 4): O −0.8 e, H
    +0.4 e, random dipoles of rms 0.26 e·A."""
    rng = np.random.default_rng(seed)
    spacing = 12.429 / 4
    box = spacing * n_side
    pos, q = [], []
    angle = math.radians(104.52)
    for ijk in np.ndindex(n_side, n_side, n_side):
        o = (np.array(ijk) + 0.5) * spacing + rng.normal(scale=0.2, size=3)
        frame = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        h1 = frame @ np.array([0.9572, 0.0, 0.0])
        h2 = frame @ (0.9572 * np.array([math.cos(angle), math.sin(angle), 0.0]))
        pos += [o, o + h1, o + h2]
        q += [-0.8, 0.4, 0.4]
    n = len(q)
    u = rng.normal(scale=0.26 / math.sqrt(3), size=(n, 3))
    t = lambda x: torch.tensor(np.array(x), dtype=DT, device=device)  # noqa: E731
    return t(pos), t(q), t(u), torch.eye(3, dtype=DT, device=device) * box


def mesh_for(cell, spacing=None, alpha=None):
    lengths = cell.reshape(-1, 3, 3)[0].norm(dim=-1).tolist()
    if spacing is not None:
        return tuple(max(int(math.ceil(length / spacing)), 2) for length in lengths)
    return tuple(follow_cell_mesh(alpha, length) for length in lengths)


# ------------------------------------------------------------------ the terms
def reference_terms(pos, q, u, cell, batch, alpha, accuracy=1e-12):
    return batched_multipole_reciprocal(
        pos,
        q,
        u,
        cell.reshape(-1, 3, 3),
        batch.long(),
        alpha,
        k_cutoff_from_accuracy(alpha, accuracy),
    )


def pme_terms(pos, q, u, cell, batch, alpha, mesh):
    return multipole_pme(pos, q, u, cell.reshape(-1, 3, 3), batch, alpha, mesh, ORDER)


def public_gather_terms(pos, q, u, cell, batch, alpha, mesh):
    """Section C: the cell-coupled spread and the public gathers."""
    from nvalchemiops.torch.interactions.electrostatics.pme_multipole import (
        _compute_bspline_moduli,
        multipole_pme_convolve,
        multipole_pme_gather_field,
        multipole_pme_gather_potential,
    )

    cell = cell.reshape(-1, 3, 3)
    b32 = batch.to(torch.int32).contiguous()
    nx, ny, nz = mesh
    m = torch.linalg.inv(cell).transpose(-1, -2).contiguous()
    zeros = torch.zeros((pos.shape[0], 3, 3), dtype=DT, device=pos.device)
    rho = torch.ops.nvalchemiops.multipole_pme_spread_unified_batch(
        pos, q, u, zeros, b32, m, nx, ny, nz, ORDER, 1
    )
    rho_k = torch.fft.rfftn(rho, dim=(1, 2, 3), norm="backward").contiguous()
    volume = torch.linalg.det(cell).abs()
    conv = multipole_pme_convolve(
        rho_k,
        pme_k_squared(cell, mesh),
        *_compute_bspline_moduli(mesh, ORDER, DT, pos.device),
        torch.full_like(volume, alpha),
        torch.zeros_like(volume),
        volume,
    )
    phi_grid = torch.fft.irfftn(conv, s=mesh, dim=(1, 2, 3), norm="forward")
    phi = 2.0 * multipole_pme_gather_potential(
        phi_grid, pos, cell, spline_order=ORDER, cell_inv_t=m, batch_idx=b32
    )
    field = -2.0 * multipole_pme_gather_field(
        phi_grid, pos, cell, spline_order=ORDER, cell_inv_t=m, batch_idx=b32
    )
    phi = phi - (2.0 * alpha / SQRT_PI) * q
    field = field + (4.0 * alpha**3 / (3.0 * SQRT_PI)) * u
    total = torch.zeros(cell.shape[0], dtype=DT, device=pos.device).index_add(
        0, batch.long(), q
    )
    phi = phi - math.pi * (total / (alpha**2 * volume))[batch.long()]
    return MultipoleTerms(0.5 * (q * phi - (u * field).sum(-1)), phi, field)


TERMS = {"pme": pme_terms, "reference": reference_terms, "public": public_gather_terms}


def parts(method, pos, q, u, cell, batch, kappa, pol, alpha, mesh=None):
    """eV: the long-range energy and the induced energies, each summed."""
    if method == "reference":
        out = reference_terms(pos, q, u, cell, batch, alpha)
    else:
        out = TERMS[method](pos, q, u, cell, batch, alpha, mesh)
    num_graphs = cell.reshape(-1, 3, 3).shape[0]
    phi, field = KE * out.potential, KE * out.field
    _, u_iq = induced_charges(phi, kappa, batch.long(), num_graphs, neutral=True)
    _, u_cheng = induced_charges(phi, kappa, batch.long(), num_graphs, neutral=False)
    _, u_iu = induced_dipoles(field, pol)
    result = {
        "E_lr": KE * out.energy.sum(),
        "U_iq": u_iq.sum(),
        "U_iq_cheng": u_cheng.sum(),
        "U_iu": u_iu.sum(),
    }
    result["total"] = result["E_lr"] + result["U_iq"] + result["U_iu"]
    return result


# ------------------------------------------------------------------ A. values
def section_a(device):
    print("\nA. values: PME against the explicit k-sum")
    cases = [
        ("ortho neutral", ORTHORHOMBIC, 0.0),
        ("triclinic neutral", TRICLINIC, 0.0),
        ("triclinic charged Q=1.3", TRICLINIC, 1.3),
    ]
    for label, cell_rows, charge in cases:
        pos, q, u, cell = multipoles(8, cell_rows, 0, charge, device)
        batch = torch.zeros(8, dtype=torch.int32, device=device)
        for alpha in (0.5, 0.71):
            ref = reference_terms(pos, q, u, cell, batch, alpha)
            for mesh_label, mesh in (
                ("h=0.2", mesh_for(cell, spacing=0.2)),
                ("rule", mesh_for(cell, alpha=alpha)),
            ):
                pme = pme_terms(pos, q, u, cell, batch, alpha, mesh)
                tag = f"{label}, alpha {alpha}, mesh {mesh} ({mesh_label})"
                record(
                    "A",
                    f"energy  {tag}",
                    KE * float((pme.energy.sum() - ref.energy.sum()).abs()),
                    KE * float(ref.energy.abs().sum()),
                    case=tag,
                )
                record(
                    "A",
                    f"Phi     {tag}",
                    KE * float((pme.potential - ref.potential).abs().max()),
                    KE * float(ref.potential.abs().max()),
                    case=tag,
                )
                record(
                    "A",
                    f"E       {tag}",
                    KE * float((pme.field - ref.field).abs().max()),
                    KE * float(ref.field.abs().max()),
                    case=tag,
                )

    # two graphs on one mesh
    a = multipoles(8, ORTHORHOMBIC, 1, 0.0, device)
    b = multipoles(6, TRICLINIC, 2, 0.8, device)
    mesh = (48, 48, 56)
    pos, q, u = (torch.cat([x, y]) for x, y in zip(a[:3], b[:3], strict=True))
    cells = torch.stack([a[3], b[3]])
    batch = torch.tensor([0] * 8 + [1] * 6, dtype=torch.int32, device=device)
    both = pme_terms(pos, q, u, cells, batch, 0.5, mesh)
    for g, (p, qq, uu, c) in enumerate((a, b)):
        one = pme_terms(
            p,
            qq,
            uu,
            c,
            torch.zeros(len(qq), dtype=torch.int32, device=device),
            0.5,
            mesh,
        )
        sel = batch.long() == g
        record(
            "A",
            f"batched vs single, graph {g}: Phi",
            KE * float((both.potential[sel] - one.potential).abs().max()),
            KE * float(one.potential.abs().max()),
        )
        record(
            "A",
            f"batched vs single, graph {g}: E",
            KE * float((both.field[sel] - one.field).abs().max()),
            KE * float(one.field.abs().max()),
        )

    # the library's own energy
    from nvalchemiops.torch.interactions.electrostatics.pme_multipole import (
        multipole_pme_reciprocal_space,
    )
    from nvalchemiops.torch.math import FIELD_CONSTANT

    to_e2_per_a = 4.0 * math.pi / FIELD_CONSTANT
    for label, cell_rows in (("ortho", ORTHORHOMBIC), ("triclinic", TRICLINIC)):
        pos, q, u, cell = multipoles(8, cell_rows, 0, 0.0, device)
        mesh = mesh_for(cell, spacing=0.2)
        batch = torch.zeros(8, dtype=torch.int32, device=device)
        ours = pme_terms(pos, q, u, cell, batch, 0.5, mesh).energy.sum()
        ref = reference_terms(pos, q, u, cell, batch, 0.5).energy.sum()
        packed = torch.cat([q[:, None], u[:, [1, 2, 0]]], dim=1)
        for k2_label, k2 in (
            ("library k2", None),
            ("our k2", pme_k_squared(cell[None], mesh)[0]),
        ):
            lib = (
                multipole_pme_reciprocal_space(
                    pos,
                    packed,
                    cell,
                    sigma=0.0,
                    alpha=0.5,
                    mesh_dimensions=mesh,
                    spline_order=ORDER,
                    k_squared=k2,
                ).sum()
                * to_e2_per_a
            )
            record(
                "A",
                f"library energy, {label}, {k2_label}: vs ours",
                KE * float((lib - ours).abs()),
                KE * float(ref.abs()),
            )
            record(
                "A",
                f"library energy, {label}, {k2_label}: vs k-sum",
                KE * float((lib - ref).abs()),
                KE * float(ref.abs()),
            )


# ------------------------------------------------------------------ B, C. derivatives
def strained(pos, cell, sym):
    return pos + pos @ sym, cell + cell @ sym


def forces_check(
    section,
    method,
    label,
    pos,
    q,
    u,
    cell,
    batch,
    kappa,
    pol,
    alpha,
    mesh,
    names,
    h=1e-5,
):
    p = pos.clone().requires_grad_(True)
    values = parts(method, p, q, u, cell, batch, kappa, pol, alpha, mesh)
    out = {}
    for name in names:
        (grad,) = torch.autograd.grad(values[name], p, retain_graph=True)
        numeric = torch.zeros_like(pos)
        for i in range(pos.shape[0]):
            for c in range(3):
                plus, minus = pos.clone(), pos.clone()
                plus[i, c] += h
                minus[i, c] -= h
                up = parts(method, plus, q, u, cell, batch, kappa, pol, alpha, mesh)[
                    name
                ]
                down = parts(method, minus, q, u, cell, batch, kappa, pol, alpha, mesh)[
                    name
                ]
                numeric[i, c] = (up - down) / (2 * h)
        record(
            section,
            f"{method:9s} {label}: forces of {name}",
            float((grad - numeric).abs().max()),
            float(numeric.abs().max()),
        )
        out[name] = -grad
    return out


def virial_check(
    section,
    method,
    label,
    pos,
    q,
    u,
    cell,
    batch,
    kappa,
    pol,
    alpha,
    mesh,
    names,
    h=1e-5,
):
    def energy(strain, name):
        sym = 0.5 * (strain + strain.T)
        p, c = strained(pos, cell, sym)
        return parts(method, p, q, u, c, batch, kappa, pol, alpha, mesh)[name]

    out = {}
    for name in names:
        zero = torch.zeros(3, 3, dtype=DT, device=pos.device, requires_grad=True)
        (grad,) = torch.autograd.grad(energy(zero, name), zero)
        numeric = torch.zeros(3, 3, dtype=DT, device=pos.device)
        for a in range(3):
            for b in range(3):
                step = torch.zeros(3, 3, dtype=DT, device=pos.device)
                step[a, b] = h
                numeric[a, b] = (energy(step, name) - energy(-step, name)) / (2 * h)
        record(
            section,
            f"{method:9s} {label}: virial of {name}",
            float((grad - numeric).abs().max()),
            float(numeric.abs().max()),
        )
        out[name] = -grad
    return out


def loss_gradient_check(
    method, label, pos, q, u, cell, batch, kappa, pol, alpha, mesh, names, kind, h=1e-6
):
    """d/dθ of the force loss or the stress loss, θ = (q, u, κ, α), against FD."""
    gen = torch.Generator(device="cpu").manual_seed(7)
    target_f = torch.randn(pos.shape, generator=gen, dtype=DT).to(pos.device)
    target_w = torch.randn((3, 3), generator=gen, dtype=DT).to(pos.device)

    def loss(name, q, u, kappa, pol):
        if kind == "force":
            p = pos.clone().requires_grad_(True)
            e = parts(method, p, q, u, cell, batch, kappa, pol, alpha, mesh)[name]
            (g,) = torch.autograd.grad(e, p, create_graph=True)
            return ((-g - target_f) ** 2).sum()
        strain = torch.zeros(3, 3, dtype=DT, device=pos.device, requires_grad=True)
        sym = 0.5 * (strain + strain.T)
        p, c = strained(pos, cell, sym)
        e = parts(method, p, q, u, c, batch, kappa, pol, alpha, mesh)[name]
        (g,) = torch.autograd.grad(e, strain, create_graph=True)
        return ((-g - target_w) ** 2).sum()

    out = {}
    for name in names:
        params = [t.clone().requires_grad_(True) for t in (q, u, kappa, pol)]
        analytic = torch.autograd.grad(loss(name, *params), params, allow_unused=True)
        out[name] = [None if a is None else a.detach() for a in analytic]
        for k, (pname, base) in enumerate(
            zip(("q", "u", "kappa", "alpha"), (q, u, kappa, pol), strict=True)
        ):
            a = analytic[k]
            if a is None:
                a = torch.zeros_like(base)
            flat = base.reshape(-1)
            numeric = torch.zeros_like(flat)
            for i in range(flat.numel()):
                args = [q, u, kappa, pol]
                plus, minus = flat.clone(), flat.clone()
                plus[i] += h
                minus[i] -= h
                args[k] = plus.reshape(base.shape)
                up = loss(name, *args).detach()
                args[k] = minus.reshape(base.shape)
                numeric[i] = (up - loss(name, *args).detach()) / (2 * h)
            scale = float(numeric.abs().max())
            if analytic[k] is None:
                # no dependence: the analytic gradient is exactly zero and the
                # differences are GPU atomic-add noise; 1e-6 absolute is the gate
                record(
                    "B" if method != "public" else "C",
                    f"{method:9s} {label}: d({kind} loss of {name})/d{pname} (none)",
                    scale,
                    1.0,
                )
                continue
            if scale < 1e-12:
                continue
            record(
                "B" if method != "public" else "C",
                f"{method:9s} {label}: d({kind} loss of {name})/d{pname}",
                float((a.reshape(-1) - numeric).abs().max()),
                scale,
            )
    return out


def section_b(device):
    print("\nB. derivatives through the PME (fractional route), and against the k-sum")
    names = ["E_lr", "U_iq", "U_iq_cheng", "U_iu", "total"]
    for label, cell_rows, charge in (
        ("triclinic charged", TRICLINIC, 1.3),
        ("ortho neutral", ORTHORHOMBIC, 0.0),
    ):
        pos, q, u, cell = multipoles(6, cell_rows, 3, charge, device)
        kappa, pol = responses(6, 3, device)
        batch = torch.zeros(6, dtype=torch.int32, device=device)
        alpha, mesh = 0.5, mesh_for(cell, spacing=0.2)
        args = (pos, q, u, cell, batch, kappa, pol, alpha, mesh)
        f_pme = forces_check("B", "pme", label, *args, names)
        w_pme = virial_check("B", "pme", label, *args, names)
        lf_pme = loss_gradient_check("pme", label, *args, names, "force")
        lw_pme = loss_gradient_check("pme", label, *args, names, "stress")
        # against the k-sum's own (exact) derivatives
        f_ref = forces_check("B", "reference", label, *args, ["total"])
        w_ref = virial_check("B", "reference", label, *args, ["total"])
        lf_ref = loss_gradient_check("reference", label, *args, ["total"], "force")
        lw_ref = loss_gradient_check("reference", label, *args, ["total"], "stress")
        record(
            "B",
            f"pme vs k-sum {label}: forces of total",
            float((f_pme["total"] - f_ref["total"]).abs().max()),
            float(f_ref["total"].abs().max()),
        )
        record(
            "B",
            f"pme vs k-sum {label}: virial of total",
            float((w_pme["total"] - w_ref["total"]).abs().max()),
            float(w_ref["total"].abs().max()),
        )
        for kind, a, b in (("force", lf_pme, lf_ref), ("stress", lw_pme, lw_ref)):
            for pname, x, y in zip(
                ("q", "u", "kappa", "alpha"), a["total"], b["total"], strict=True
            ):
                record(
                    "B",
                    f"pme vs k-sum {label}: d({kind} loss)/d{pname}",
                    float((x - y).abs().max()),
                    float(y.abs().max()),
                )


def section_c(device):
    print("\nC. the public gathers (the cell is not differentiated)")
    names = ["E_lr", "U_iq", "U_iu", "total"]
    pos, q, u, cell = multipoles(6, TRICLINIC, 3, 1.3, device)
    kappa, pol = responses(6, 3, device)
    batch = torch.zeros(6, dtype=torch.int32, device=device)
    args = (pos, q, u, cell, batch, kappa, pol, 0.5, mesh_for(cell, spacing=0.2))
    forces_check("C", "public", "triclinic charged", *args, names)
    virial_check("C", "public", "triclinic charged", *args, names)
    loss_gradient_check("public", "triclinic charged", *args, ["total"], "force")


# ------------------------------------------------------------------ D. cost
def training_step(method, pos, leaves, cell, batch, alpha, mesh, target):
    """Φ, E, U, forces with create_graph, then the force-loss backward."""
    p = pos.clone().requires_grad_(True)
    q, u, kappa, pol = leaves
    e = parts(method, p, q, u, cell, batch, kappa, pol, alpha, mesh)["total"]
    (g,) = torch.autograd.grad(e, p, create_graph=True)
    (((-g - target) ** 2).sum() + e).backward()


def section_d(device):
    print("\nD. cost of the long-range part of a training step (alpha 0.71)")
    alpha = 0.71
    for n_side in (4, 8):
        pos, q, u, cell = water(n_side, 0, device)
        n = len(q)
        kappa, pol = responses(n, 0, device)
        batch = torch.zeros(n, dtype=torch.int32, device=device)
        mesh = mesh_for(cell, alpha=alpha)
        target = torch.zeros_like(pos)
        for method in ("pme", "reference"):
            leaves = [t.clone().requires_grad_(True) for t in (q, u, kappa, pol)]
            run = (method, pos, leaves, cell, batch, alpha, mesh, target)
            try:
                for _ in range(3):
                    training_step(*run)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                reps = 10
                for _ in range(reps):
                    training_step(*run)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ms = 1e3 * (time.perf_counter() - t0) / reps
                peak = (
                    torch.cuda.max_memory_allocated(device) / 2**30
                    if device.type == "cuda"
                    else float("nan")
                )
            except RuntimeError as exc:  # out of memory, say
                ms, peak = float("nan"), float("nan")
                print(f"  {method}: {exc!r}")
            entry = {
                "molecules": n // 3,
                "atoms": n,
                "method": method,
                "ms": ms,
                "peak_GiB": peak,
                "mesh": mesh if method == "pme" else None,
            }
            REPORT["D"].append(entry)
            print(
                f"  {n // 3:4d} molecules ({n} atoms) {method:9s}: {ms:8.1f} ms/step, "
                f"peak {peak:.2f} GiB" + (f", mesh {mesh}" if method == "pme" else "")
            )


# ------------------------------------------------------------------ E. water mesh
def section_e(device):
    """The mesh error where it matters: 64 water-like molecules, alpha 0.71."""
    print("\nE. mesh error, 64 water-like molecules (192 atoms, 12.43 A), alpha 0.71")
    alpha = 0.71
    pos, q, u, cell = water(4, 0, device)
    batch = torch.zeros(len(q), dtype=torch.int32, device=device)

    def terms(method, mesh):
        p = pos.clone().requires_grad_(True)
        out = (
            reference_terms(p, q, u, cell, batch, alpha, accuracy=1e-12)
            if method == "reference"
            else pme_terms(p, q, u, cell, batch, alpha, mesh)
        )
        (grad,) = torch.autograd.grad(KE * out.energy.sum(), p)
        return KE * out.potential.detach(), KE * out.field.detach(), -grad

    phi0, field0, force0 = terms("reference", None)
    for n in (18, 24, 32, 48):
        phi, field, force = terms("pme", (n, n, n))
        rms = lambda a, b: float(((a - b) ** 2).mean().sqrt())  # noqa: E731
        entry = {
            "mesh": n,
            "spacing_A": 12.429 / n,
            "force_rms_meV_A": 1e3 * rms(force, force0),
            "phi_rms_mV": 1e3 * rms(phi, phi0),
            "field_rms_mV_A": 1e3 * rms(field, field0),
            "force_scale_meV_A": 1e3 * float((force0**2).mean().sqrt()),
            "field_scale_mV_A": 1e3 * float((field0**2).mean().sqrt()),
        }
        REPORT["E"].append(entry)
        print(
            f"  mesh {n:2d}^3 (h {entry['spacing_A']:.2f} A): force rms "
            f"{entry['force_rms_meV_A']:.3f} meV/A of {entry['force_scale_meV_A']:.0f}, "
            f"Phi rms {entry['phi_rms_mV']:.3f} mV, E rms {entry['field_rms_mV_A']:.3f} "
            f"mV/A of {entry['field_scale_mV_A']:.0f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json", default=None)
    parser.add_argument("--sections", default="ABCDE")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; refusing to fall back to the CPU")
        return 2
    REPORT["versions"] = {
        d: metadata.version(d)
        for d in ("torch", "nvalchemi-toolkit-ops", "warp-lang", "mace-torch")
    }
    REPORT["device"] = str(device)
    if device.type == "cuda":
        REPORT["gpu"] = torch.cuda.get_device_name(device)
    print(
        json.dumps(
            {
                "versions": REPORT["versions"],
                "device": REPORT["device"],
                "gpu": REPORT.get("gpu"),
            }
        )
    )
    t0 = time.perf_counter()
    for key, fn in (
        ("A", section_a),
        ("B", section_b),
        ("C", section_c),
        ("D", section_d),
        ("E", section_e),
    ):
        if key in args.sections:
            t = time.perf_counter()
            fn(device)
            print(f"  ({key}: {time.perf_counter() - t:.0f} s)")
    REPORT["seconds"] = time.perf_counter() - t0
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(REPORT, fh, indent=1)
        print(f"wrote {args.json}")
    worst = [e for s in "ABC" for e in REPORT[s] if e["verdict"] == "WRONG"]
    print(f"\n{len(worst)} WRONG of {sum(len(REPORT[s]) for s in 'ABC')} measurements")
    return 0


if __name__ == "__main__":
    sys.exit(main())
