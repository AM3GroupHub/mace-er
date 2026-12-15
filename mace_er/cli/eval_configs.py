"""``mace_er_eval_configs``: ``mace_eval_configs`` that reads the total charge.

The stock script builds its configurations with an empty ``KeySpecification``,
so every frame is evaluated at total charge 0. This one uses MACE's default
keys updated from ``--total_charge_key``/``--charges_key`` and additionally
writes ``MACE_charges``, ``MACE_energy_long_range``, ``MACE_energy_short_range``
(and, with ``--return_node_energies``, ``MACE_node_energies`` including the
long-range part). ``--long_range`` swaps the model's runtime reciprocal
settings first (e.g. ``'{"method": "ewald", "accuracy": 1e-8}'`` as a cross-check).
``--eps_inf`` writes ``MACE_charges`` times ``sqrt(eps_inf)`` (the convention
of the calculator and the MD engine; energies and forces are unchanged), and
for a model with dipoles, quadrupoles or induced charges but no
polarizability its ``MACE_dipoles``, ``MACE_quadrupoles`` and
``MACE_induced_charges`` too.

A model with dipoles or induced terms (docs/multipoles.md) adds the per-atom
arrays ``MACE_dipoles``, ``MACE_kappa``, ``MACE_atomic_polarizability``
(flattened to 9 columns when a tensor), ``MACE_potential``, ``MACE_field``,
``MACE_induced_charges`` and ``MACE_induced_dipoles``, and one with
quadrupoles ``MACE_quadrupoles`` and ``MACE_field_gradient`` (9 columns). With
a polarizability they stay latent, like its ``MACE_charges``, and
``--eps_inf`` adds ``MACE_chi``, ``MACE_eps_e`` and the physical
``MACE_polarizability``
(9 numbers, A³) per frame.

``--neighbor_list`` (``auto``, the default, builds the graphs on the GPU with
``--device cuda``; ``cpu`` keeps MACE's matscipy path) says where the batches
are built (:mod:`mace_er.gpu_graph`); the two agree to round-off.
"""

from __future__ import annotations

import argparse

import ase.io
import numpy as np
import torch
from mace.tools import torch_tools

from mace_er.ase import MULTIPOLE_RESULT_KEYS, SCREENED_MULTIPOLE_KEYS
from mace_er.cli._common import (
    add_device_options,
    add_loader_options,
    load,
    read_frames,
)
from mace_er.fitting.charge import screening_factor
from mace_er.lr.induced import frame_polarizability
from mace_er.model import MACEER
from mace_er.register import read_lr_arguments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--configs", help="path to XYZ configurations", required=True)
    parser.add_argument("--model", help="path to model", required=True)
    parser.add_argument("--output", help="output path", required=True)
    add_device_options(parser, batch_size=16)
    parser.add_argument("--compute_stress", action="store_true", default=False)
    parser.add_argument("--return_node_energies", action="store_true", default=False)
    parser.add_argument("--info_prefix", type=str, default="MACE_")
    add_loader_options(
        parser, total_charge_help="atoms.info key holding the total charge"
    )
    parser.add_argument(
        "--charges_key",
        type=str,
        default="REF_charges",
        help="atoms.arrays key holding reference charges (read, unused)",
    )
    parser.add_argument(
        "--mesh_follow_cell",
        action="store_true",
        default=False,
        help="PME: grow each fixed mesh axis to ceil(2 alpha L) for cells larger than trained",
    )
    parser.add_argument(
        "--charge_filter",
        type=str,
        default=None,
        help="override the trained charge filter: 'c_t,delta', or 'off'",
    )
    parser.add_argument(
        "--long_range",
        type=str,
        default=None,
        help="runtime reciprocal settings override (JSON string or file)",
    )
    parser.add_argument(
        "--eps_inf",
        type=float,
        default=None,
        help="high-frequency dielectric constant. Models without a polarizability: "
        "MACE_charges (and dipoles, induced charges) are written times "
        "sqrt(eps_inf). Models with one: chi, eps_e and the physical "
        "polarizability are added (the paper's Eqs. 24-25, 30). Energies and "
        "forces are unchanged",
    )
    return parser


def parse_charge_filter(spec: str):
    """``'off'``/``'false'`` -> False; ``'c_t,delta'`` -> (c_t, delta)."""
    if spec.strip().lower() in ("off", "false", "none"):
        return False
    return tuple(float(x) for x in spec.replace("[", "").replace("]", "").split(","))


def _write_physical_polarizability(atoms, alpha, eps_inf: float, prefix: str) -> None:
    """``chi``, ``eps_e`` and the system polarizability (A³, 9 numbers) of one frame."""
    chi, eps_e, total = frame_polarizability(
        alpha, atoms.cell.array, atoms.pbc, eps_inf
    )
    atoms.info[prefix + "chi"] = chi
    atoms.info[prefix + "eps_e"] = eps_e
    atoms.info[prefix + "polarizability"] = total.numpy().reshape(-1)


def _per_frame(values: torch.Tensor, splits: np.ndarray) -> list[np.ndarray]:
    """A batch's per-atom ``values``, one array per frame."""
    return np.split(torch_tools.to_numpy(values), splits, axis=0)[:-1]


def run(args: argparse.Namespace) -> list:
    model, device = load(args)
    long_range = args.long_range
    mesh_follow_cell = getattr(args, "mesh_follow_cell", False)
    charge_filter = getattr(args, "charge_filter", None)
    eps_inf = getattr(args, "eps_inf", None)
    screening = screening_factor(1.0 if eps_inf is None else eps_inf)
    for flag, value in (
        ("--long_range", long_range),
        ("--mesh_follow_cell", mesh_follow_cell),
        ("--charge_filter", charge_filter),
        ("--eps_inf", screening != 1.0),
    ):
        if value and not isinstance(model, MACEER):
            raise ValueError(f"{flag} only applies to a MACEER model")
    if long_range:
        model.set_long_range(**read_lr_arguments(long_range))
    if mesh_follow_cell and model.lr_settings.reciprocal.get("method") == "pme":
        model.set_long_range(mesh_follow_cell=True)
    if charge_filter:
        model.set_charge_filter(parse_charge_filter(charge_filter))
    if isinstance(model, MACEER) and model.lr_settings.induced_dipole is not None:
        # latent charges, like every other output of a model with a
        # polarizability; its factor is written as eps_e
        screening = 1.0

    atoms_list, loader = read_frames(args, model, ":", charges_key=args.charges_key)

    energies, forces_all, stresses = [], [], []
    extras = {
        key: []
        for key in (
            "charges",
            "energy_long_range",
            "energy_short_range",
            "node_energy",
            *MULTIPOLE_RESULT_KEYS,
        )
    }
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.to_dict(), compute_stress=args.compute_stress)
        energies.append(torch_tools.to_numpy(out["energy"]))
        splits = batch.ptr[1:].cpu().numpy()
        forces_all.extend(_per_frame(out["forces"], splits))
        if args.compute_stress:
            stresses.append(torch_tools.to_numpy(out["stress"]))
        for key in ("energy_long_range", "energy_short_range"):
            if out.get(key) is not None:
                extras[key].append(torch_tools.to_numpy(out[key]))
        if out.get("charges") is not None:
            extras["charges"].extend(_per_frame(out["charges"] * screening, splits))
        if args.return_node_energies:
            extras["node_energy"].extend(_per_frame(out["node_energy"], splits))
        for key in MULTIPOLE_RESULT_KEYS:
            if out.get(key) is not None:
                value = out[key].detach()
                if key in SCREENED_MULTIPOLE_KEYS:
                    value = value * screening
                extras[key].extend(_per_frame(value, splits))

    energies = np.concatenate(energies)
    assert len(atoms_list) == len(energies) == len(forces_all)
    per_frame_scalars = {
        k: np.concatenate(v) for k, v in extras.items() if k.startswith("energy") and v
    }
    if args.compute_stress:
        stresses = np.concatenate(stresses)
    prefix = args.info_prefix
    for i, atoms in enumerate(atoms_list):
        atoms.calc = None
        atoms.info[prefix + "energy"] = float(energies[i])
        atoms.arrays[prefix + "forces"] = forces_all[i]
        if args.compute_stress:
            atoms.info[prefix + "stress"] = stresses[i]
        for key, values in per_frame_scalars.items():
            atoms.info[prefix + key] = float(values[i])
        if extras["charges"]:
            atoms.arrays[prefix + "charges"] = extras["charges"][i]
        if args.return_node_energies:
            atoms.arrays[prefix + "node_energies"] = extras["node_energy"][i]
        for key in MULTIPOLE_RESULT_KEYS:
            if extras[key]:
                value = extras[key][i]
                if value.ndim > 2:  # (N, 3, 3): extxyz arrays are (N,) or (N, k)
                    value = value.reshape(len(atoms), -1)
                atoms.arrays[prefix + key] = value
        if eps_inf is not None and extras["atomic_polarizability"]:
            _write_physical_polarizability(
                atoms, extras["atomic_polarizability"][i], eps_inf, prefix
            )
    ase.io.write(args.output, images=atoms_list, format="extxyz")
    return atoms_list


def main(argv=None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
