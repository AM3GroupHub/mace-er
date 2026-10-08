"""``mace_lr_eval_configs``: ``mace_eval_configs`` that reads the total charge.

The stock script builds its configurations with an empty ``KeySpecification``,
so every frame is evaluated at total charge 0. This one uses MACE's default
keys updated from ``--total_charge_key``/``--charges_key`` and additionally
writes ``MACE_charges``, ``MACE_energy_long_range``, ``MACE_energy_short_range``
(and, with ``--return_node_energies``, ``MACE_node_energies`` including the
long-range part). ``--long_range`` swaps the model's runtime reciprocal
settings first (e.g. ``'{"method": "ewald", "accuracy": 1e-8}'`` as a cross-check).
"""

from __future__ import annotations

import argparse

import ase.io
import numpy as np
import torch
from mace import data
from mace.tools import torch_geometric, torch_tools, utils

import mace_lr  # noqa: F401
from mace_lr.model import MACELR
from mace_lr.register import read_lr_arguments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--configs", help="path to XYZ configurations", required=True)
    parser.add_argument("--model", help="path to model", required=True)
    parser.add_argument("--output", help="output path", required=True)
    parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--default_dtype", type=str, choices=["float32", "float64"], default="float64"
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--compute_stress", action="store_true", default=False)
    parser.add_argument("--return_node_energies", action="store_true", default=False)
    parser.add_argument("--info_prefix", type=str, default="MACE_")
    parser.add_argument("--head", type=str, default=None)
    parser.add_argument(
        "--total_charge_key",
        type=str,
        default="total_charge",
        help="atoms.info key holding the total charge",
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
    return parser


def parse_charge_filter(spec: str):
    """``'off'``/``'false'`` -> False; ``'c_t,delta'`` -> (c_t, delta)."""
    if spec.strip().lower() in ("off", "false", "none"):
        return False
    return tuple(float(x) for x in spec.replace("[", "").replace("]", "").split(","))


def run(args: argparse.Namespace) -> list:
    torch_tools.set_default_dtype(args.default_dtype)
    device = torch_tools.init_device(args.device)
    model = torch.load(f=args.model, map_location=args.device, weights_only=False)
    model = model.to(args.device)
    for param in model.parameters():
        param.requires_grad = False
    if args.long_range:
        if not isinstance(model, MACELR):
            raise ValueError("--long_range only applies to a MACELR model")
        model.set_long_range(**read_lr_arguments(args.long_range))
    if getattr(args, "mesh_follow_cell", False):
        if not isinstance(model, MACELR):
            raise ValueError("--mesh_follow_cell only applies to a MACELR model")
        if model.lr_settings.reciprocal.get("method") == "pme":
            model.set_long_range(mesh_follow_cell=True)
    if getattr(args, "charge_filter", None):
        if not isinstance(model, MACELR):
            raise ValueError("--charge_filter only applies to a MACELR model")
        model.set_charge_filter(parse_charge_filter(args.charge_filter))

    atoms_list = ase.io.read(args.configs, index=":")
    heads = getattr(model, "heads", None)
    if args.head is not None:
        assert heads is not None and args.head in heads, (
            f"head {args.head!r} not in {heads}"
        )
        head_name = args.head
    else:
        head_name = "Default"
    keyspec = data.KeySpecification.from_defaults()
    data.update_keyspec_from_kwargs(
        keyspec,
        {"total_charge_key": args.total_charge_key, "charges_key": args.charges_key},
    )
    configs = [
        data.config_from_atoms(a, key_specification=keyspec, head_name=head_name)
        for a in atoms_list
    ]
    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    loader = torch_geometric.dataloader.DataLoader(
        dataset=[
            data.AtomicData.from_config(
                c, z_table=z_table, cutoff=float(model.r_max), heads=heads
            )
            for c in configs
        ],
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    energies, forces_all, stresses = [], [], []
    extras = {
        key: []
        for key in ("charges", "energy_long_range", "energy_short_range", "node_energy")
    }
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.to_dict(), compute_stress=args.compute_stress)
        energies.append(torch_tools.to_numpy(out["energy"]))
        splits = batch.ptr[1:].cpu().numpy()
        forces_all.extend(
            np.split(torch_tools.to_numpy(out["forces"]), splits, axis=0)[:-1]
        )
        if args.compute_stress:
            stresses.append(torch_tools.to_numpy(out["stress"]))
        for key in ("energy_long_range", "energy_short_range"):
            if out.get(key) is not None:
                extras[key].append(torch_tools.to_numpy(out[key]))
        if out.get("charges") is not None:
            extras["charges"].extend(
                np.split(torch_tools.to_numpy(out["charges"]), splits, axis=0)[:-1]
            )
        if args.return_node_energies:
            extras["node_energy"].extend(
                np.split(torch_tools.to_numpy(out["node_energy"]), splits, axis=0)[:-1]
            )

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
    ase.io.write(args.output, images=atoms_list, format="extxyz")
    return atoms_list


def main(argv=None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
