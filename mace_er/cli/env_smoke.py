"""Environment smoke test: imports, PME against a pure-torch oracle, double backward, first-call time.

The checks use nothing from ``mace_er``, so a failure points at the
environment, not at the package. Being a module of the package, it still runs
``import mace_er`` first, whose version guard refuses a mace-torch or
nvalchemi-toolkit-ops release it does not support before any check starts
(that import loads warp but does not initialise it, so ``--cold-cache`` still
takes effect). Run it in the target env::

    mace_er_env_smoke --device cuda
    mace_er_env_smoke --device cpu --json smoke_cpu.json
    mace_er_env_smoke --device cuda --cold-cache   # true first-compile time

``python -m mace_er.cli.env_smoke`` is the same command.

Checks
------
1. ``nvalchemiops.torch.interactions.electrostatics.{ewald,pme,k_vectors,slab}`` import.
2. On a fixed 16-charge / 10 A cube / alpha 0.5 system (float64):
        a. PME (32^3, spline order 6)  vs a pure-torch k-sum oracle:  rel <= 1e-7
        b. explicit Ewald (nvalchemiops) vs the same oracle:          rel <= 1e-9
        c. spline order 6 keeps the reciprocal sum (the order >= 7 and 0.3.x
           failure mode returns -E_self alone)
        d. ``energy_reduction="system"`` is accepted and equals the per-atom sum
        e. a force loss double-backwards to the charges (finite; PME and Ewald agree)
3. The first GPU call (warp module load + kernel compile) takes < 60 s.

Units: nvalchemiops works in e^2/A (Coulomb constant k_e = 1). eV values are
obtained with k_e = ase.units.Hartree * ase.units.Bohr (CODATA 2014 in ASE's
default unit system), see docs/conventions.md.

Recipe (fixed so numbers are comparable across machines and sessions):
    gen = torch.Generator("cpu").manual_seed(0)
    positions = torch.rand(16, 3, generator=gen, dtype=float64) * 10.0
    charges   = torch.randn(16, generator=gen, dtype=float64); charges -= charges.mean()
    cell      = 10 * I3;  alpha = 0.5
The oracle is recomputed in place; the literal below was measured once for
this recipe and is logged for reference only.
"""

from __future__ import annotations

# isort: off
import mace  # noqa: F401  -- sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; must stay first

# isort: on
import argparse
import importlib.metadata as metadata
import json
import math
import os
import sys
import tempfile
import time

import torch

#: k_e in eV*A/e^2 from ase.units defaults (CODATA 2014); see docs/conventions.md.
K_E_EV_A = 14.399645351950541
#: Measured in the planning session (2026-09-17) for the recipe above, e^2/A.
REFERENCE_E2_PER_A = -4.086909572769237

N_ATOMS = 16
BOX = 10.0
MESH = (32, 32, 32)
SPLINE_ORDER = 6
EWALD_ACCURACY = 1e-12  # k_cutoff = 2 alpha sqrt(-ln accuracy)


def make_system(device: torch.device):
    gen = torch.Generator("cpu").manual_seed(0)
    positions = torch.rand(N_ATOMS, 3, generator=gen, dtype=torch.float64) * BOX
    charges = torch.randn(N_ATOMS, generator=gen, dtype=torch.float64)
    charges = charges - charges.mean()
    cell = torch.eye(3, dtype=torch.float64) * BOX
    return positions.to(device), charges.to(device), cell.to(device)


def oracle_reciprocal_energy(positions, charges, cell, alpha, accuracy=1e-14):
    """Pure-torch Ewald reciprocal energy, e^2/A: recip - self - background.

    Full k-sum (no half-space trick), cutoff from ``accuracy``: every k with
    exp(-k^2 / 4 alpha^2) > accuracy is included. Cell rows are lattice vectors.
    """
    volume = torch.linalg.det(cell).abs()
    recip_vectors = (
        2.0 * math.pi * torch.linalg.inv(cell).T
    )  # rows b_i, a_i.b_j = 2pi d_ij
    k_cut = 2.0 * alpha * math.sqrt(-math.log(accuracy))
    # |n_i| = |k . a_i| / 2pi <= k_cut |a_i| / 2pi for any cell shape
    n_max = torch.ceil(k_cut * cell.norm(dim=1) / (2.0 * math.pi)).long().tolist()
    ranges = [torch.arange(-n, n + 1, device=positions.device) for n in n_max]
    miller = torch.cartesian_prod(*ranges).to(positions.dtype)
    miller = miller[(miller != 0).any(dim=1)]
    k = miller @ recip_vectors
    k2 = (k * k).sum(dim=1)
    keep = k2 <= k_cut**2
    k, k2 = k[keep], k2[keep]
    phase = positions @ k.T  # (N, K)
    real = (charges[:, None] * torch.cos(phase)).sum(dim=0)
    imag = (charges[:, None] * torch.sin(phase)).sum(dim=0)
    structure2 = real**2 + imag**2
    e_recip = (2.0 * math.pi / volume) * (
        torch.exp(-k2 / (4.0 * alpha**2)) / k2 * structure2
    ).sum()
    e_self = alpha / math.sqrt(math.pi) * (charges**2).sum()
    total_charge = charges.sum()
    e_background = math.pi * total_charge**2 / (2.0 * alpha**2 * volume)
    return {
        "recip": e_recip.item(),
        "self": e_self.item(),
        "background": e_background.item(),
        "total": (e_recip - e_self - e_background).item(),
        "n_kvectors": int(k.shape[0]),
        "k_cutoff": k_cut,
    }


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--json", default=None, help="write all measured numbers here")
    parser.add_argument(
        "--cold-cache",
        action="store_true",
        help="use an empty warp kernel cache so the first-call check measures a real compile",
    )
    args = parser.parse_args()

    if args.cold_cache:
        cache = tempfile.mkdtemp(prefix="warp-cold-cache-")
        os.environ["WARP_CACHE_PATH"] = cache
        print(f"cold warp kernel cache: {cache}")

    device = torch.device(args.device)
    alpha = args.alpha
    report: dict = {"device": str(device), "alpha": alpha, "versions": {}, "checks": {}}
    failures = 0

    def check(name: str, passed: bool, detail: str):
        nonlocal failures
        failures += 0 if passed else 1
        report["checks"][name] = {"pass": bool(passed), "detail": detail}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    # ---- versions ----------------------------------------------------------
    for dist in (
        "mace-torch",
        "torch",
        "nvalchemi-toolkit-ops",
        "warp-lang",
        "e3nn",
        "ase",
        "torch-pme",
    ):
        try:
            report["versions"][dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            report["versions"][dist] = None
    report["versions"]["torch_cuda"] = torch.version.cuda
    report["versions"]["python"] = sys.version.split()[0]
    print("versions:", json.dumps(report["versions"]))
    if device.type == "cuda":
        report["gpu"] = torch.cuda.get_device_name(device)
        report["gpu_capability"] = torch.cuda.get_device_capability(device)
        print(f"gpu: {report['gpu']} capability {report['gpu_capability']}")

    # ---- --------------------------------------------------------------
    try:
        from nvalchemiops.torch.interactions.electrostatics import slab  # noqa: F401
        from nvalchemiops.torch.interactions.electrostatics.ewald import (
            ewald_reciprocal_space,
        )
        from nvalchemiops.torch.interactions.electrostatics.k_vectors import (
            generate_k_vectors_ewald_summation,
        )
        from nvalchemiops.torch.interactions.electrostatics.pme import (
            pme_reciprocal_space,
        )
    except Exception as exc:
        check("electrostatics modules import", False, repr(exc))
        return _finish(report, args, failures)
    check(
        "electrostatics modules import",
        True,
        f"nvalchemi-toolkit-ops {report['versions']['nvalchemi-toolkit-ops']}",
    )

    # ---- warp ----------------------------------------------------------------
    import warp as wp

    t0 = time.perf_counter()
    wp.init()
    report["warp_init_s"] = time.perf_counter() - t0
    runtime = None
    for path in ("_src.context.runtime", "context.runtime"):
        obj = wp
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            runtime = obj
            break
        except AttributeError:
            continue
    report["warp_toolkit_version"] = getattr(runtime, "toolkit_version", None)
    report["warp_driver_version"] = getattr(runtime, "driver_version", None)
    report["warp_devices"] = [str(d) for d in wp.get_devices()]
    if device.type == "cuda":
        report["warp_cuda_arch"] = wp.get_device("cuda:0").arch
    print(
        f"warp {wp.config.version}: init {report['warp_init_s']:.2f} s, toolkit "
        f"{report['warp_toolkit_version']}, driver {report['warp_driver_version']}, "
        f"devices {report['warp_devices']}, arch {report.get('warp_cuda_arch')}"
    )

    # ---- system and oracle ---------------------------------------------------
    positions, charges, cell = make_system(device)
    oracle = oracle_reciprocal_energy(positions, charges, cell, alpha)
    report["oracle"] = oracle
    print(
        "oracle (e^2/A): recip {recip:+.12f}  self {self:+.12f}  background "
        "{background:+.3e}  total {total:+.12f}  [{n_kvectors} k-vectors, k_cut "
        "{k_cutoff:.3f} 1/A]".format(**oracle)
    )
    print(
        f"oracle total in eV: {oracle['total'] * K_E_EV_A:+.8f}   "
        f"(planning-session literal {REFERENCE_E2_PER_A:+.15f} e^2/A, "
        f"difference {oracle['total'] - REFERENCE_E2_PER_A:+.3e}; informational)"
    )
    try:
        from ase.units import Bohr, Hartree

        k_e_ase = Hartree * Bohr
        print(
            f"k_e: ase.units Hartree*Bohr = {k_e_ase:.15f}, literal {K_E_EV_A:.15f}, "
            f"rel diff {abs(k_e_ase - K_E_EV_A) / K_E_EV_A:.1e} (informational)"
        )
        report["k_e_ase"] = k_e_ase
    except Exception as exc:
        print(f"ase.units unavailable: {exc!r}")

    batch_idx = torch.zeros(N_ATOMS, dtype=torch.int32, device=device)
    cell_b = cell.view(1, 3, 3)
    k_cutoff = 2.0 * alpha * math.sqrt(-math.log(EWALD_ACCURACY))
    alpha_t = torch.full((1,), alpha, dtype=torch.float64, device=device)

    def pme_per_atom(pos, q, reduction="atom"):
        return pme_reciprocal_space(
            pos,
            q,
            cell_b,
            alpha=alpha,
            mesh_dimensions=MESH,
            spline_order=SPLINE_ORDER,
            batch_idx=batch_idx,
            energy_reduction=reduction,
        )

    def ewald_per_atom(pos, q):
        # k-vectors regenerated from the cell on every call (they must deform
        # with a strained cell for a physical virial).
        k_vectors = generate_k_vectors_ewald_summation(cell_b, k_cutoff)
        return ewald_reciprocal_space(
            pos,
            q,
            cell_b,
            k_vectors,
            alpha_t,
            batch_idx=batch_idx,
            energy_reduction="atom",
        )

    # ---- first call -----------------------------------------------------
    _sync(device)
    t0 = time.perf_counter()
    e_pme_atom = pme_per_atom(positions, charges)
    _sync(device)
    first_call = time.perf_counter() - t0
    report["first_pme_call_s"] = first_call
    if device.type == "cuda":
        check("first GPU PME call < 60 s", first_call < 60.0, f"{first_call:.2f} s")
    else:
        print(f"[info] first CPU PME call (warp CPU compile): {first_call:.2f} s")
    _sync(device)
    t0 = time.perf_counter()
    pme_per_atom(positions, charges)
    _sync(device)
    report["second_pme_call_s"] = time.perf_counter() - t0
    print(f"second PME call: {report['second_pme_call_s'] * 1e3:.2f} ms")

    # ---- PME vs oracle -------------------------------------------------
    e_pme = e_pme_atom.sum().item()
    rel_pme = abs(e_pme - oracle["total"]) / abs(oracle["total"])
    report["pme_total"] = e_pme
    report["pme_rel_err"] = rel_pme
    check(
        f"PME {MESH[0]}^3 order {SPLINE_ORDER} vs oracle rel <= 1e-7",
        rel_pme <= 1e-7,
        f"E_pme {e_pme:+.12f} e^2/A, rel err {rel_pme:.2e}",
    )

    # ---- Ewald vs oracle -----------------------------------------------
    _sync(device)
    t0 = time.perf_counter()
    e_ewald_atom = ewald_per_atom(positions, charges)
    _sync(device)
    report["first_ewald_call_s"] = time.perf_counter() - t0
    e_ewald = e_ewald_atom.sum().item()
    rel_ewald = abs(e_ewald - oracle["total"]) / abs(oracle["total"])
    report["ewald_total"] = e_ewald
    report["ewald_rel_err"] = rel_ewald
    check(
        "explicit Ewald vs oracle rel <= 1e-9",
        rel_ewald <= 1e-9,
        f"E_ewald {e_ewald:+.12f} e^2/A, rel err {rel_ewald:.2e}, k_cut {k_cutoff:.3f}, "
        f"first call {report['first_ewald_call_s']:.2f} s",
    )

    # ---- spline order 6 keeps the k-sum ---------------------------------
    # nvalchemiops returns recip - self - background; adding the self and
    # background terms back must reproduce the (positive) oracle k-sum. The
    # order >= 7 / 0.3.x failure mode returns -E_self alone (recon ~ 0).
    recon = e_pme + oracle["self"] + oracle["background"]
    rel_recon = abs(recon - oracle["recip"]) / abs(oracle["recip"])
    report["pme_recip_reconstructed"] = recon
    check(
        "spline order 6 keeps the reciprocal sum",
        recon > 0 and rel_recon <= 1e-5,
        f"E_pme + self + bg = {recon:+.9f} vs oracle recip {oracle['recip']:+.9f} "
        f"(rel {rel_recon:.1e}); -E_self alone would be {-oracle['self']:+.6f}",
    )

    # ---- energy_reduction="system" --------------------------------------
    try:
        e_sys = pme_per_atom(positions, charges, reduction="system")
        ok = tuple(e_sys.shape) == (1,) and abs(e_sys.item() - e_pme) <= 1e-10 * max(
            1.0, abs(e_pme)
        )
        detail = f"shape {tuple(e_sys.shape)}, |E_sys - sum(E_atom)| = {abs(e_sys.item() - e_pme):.1e}"
    except Exception as exc:
        ok, detail = False, repr(exc)
    check("energy_reduction='system' accepted", ok, detail)

    # ---- double backward through a force loss ---------------------------
    grads = {}
    finite = True
    detail_parts = []
    for name, fn in (("pme", pme_per_atom), ("ewald", ewald_per_atom)):
        try:
            pos = positions.clone().requires_grad_(True)
            q = charges.clone().requires_grad_(True)
            energy = fn(pos, q).sum()
            (grad_pos,) = torch.autograd.grad(energy, pos, create_graph=True)
            forces = -grad_pos
            loss = (forces * forces).sum()
            (grad_q,) = torch.autograd.grad(loss, q)
            grads[name] = grad_q.detach()
            finite &= bool(torch.isfinite(grad_q).all())
            detail_parts.append(
                f"{name}: max|dloss/dq| {grad_q.abs().max().item():.4e}"
            )
        except Exception as exc:
            finite = False
            detail_parts.append(f"{name}: {exc!r}")
    if len(grads) == 2:
        rel_diff = (
            (grads["pme"] - grads["ewald"]).abs().max() / grads["ewald"].abs().max()
        ).item()
        report["force_loss_dq_pme_vs_ewald_rel"] = rel_diff
        detail_parts.append(f"pme vs ewald rel {rel_diff:.2e}")
        agree = rel_diff <= 1e-3
    else:
        agree = False
    check(
        "force-loss double backward (finite, pme ~ ewald)",
        finite and agree,
        "; ".join(detail_parts),
    )

    return _finish(report, args, failures)


def _finish(report, args, failures) -> int:
    report["all_passed"] = failures == 0
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2, default=str)
        print(f"wrote {args.json}")
    if failures == 0:
        print("ALL CHECKS PASSED")
        return 0
    print(f"{failures} CHECK(S) FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
