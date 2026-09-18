"""``mace_lr_headroom``: how much force lives beyond the cutoff?

Before spending GPU time on a joint model, ask whether the data has anything
for the long-range term to explain. For each frame, with given charges (a
per-element map such as ``"O:-0.8,H:0.4"``, or a MACELR's own charges), the
Coulomb force on every atom from all pairs and images **beyond** ``r_max`` is
computed as the exact Ewald total minus the bare ``1/r`` sum over pairs within
``r_max`` -- the part no cutoff-``r_max`` network can represent -- and reported
relative to the label force RMS. deepmd-lr's synthetic benchmark had 17.7 %
beyond 6 A (a 0.37 eV/A floor for the local model); RPBE water has far less.
"""

from __future__ import annotations

import argparse
import math

import ase.data
import ase.io
import numpy as np
import torch

import mace_lr  # noqa: F401
from mace_lr.lr.reference import realspace_erfc_energy, reciprocal_energy_per_atom
from mace_lr.units import COULOMB_CONSTANT_EV_A


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--configs", required=True)
    parser.add_argument(
        "--r_max", type=float, required=True, help="the short-range cutoff to test"
    )
    parser.add_argument(
        "--charges",
        type=str,
        default=None,
        help='per-element charges, e.g. "O:-0.8,H:0.4"',
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="MACELR whose predicted charges to use instead",
    )
    parser.add_argument(
        "--forces_key",
        type=str,
        default="REF_forces",
        help="arrays key of the label forces (or ASE calculator forces)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Ewald split for the exact total (any value; the answer does not depend on it)",
    )
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


def parse_charge_map(spec: str) -> dict[int, float]:
    out = {}
    for item in spec.split(","):
        sym, val = item.split(":")
        out[ase.data.atomic_numbers[sym.strip()]] = float(val)
    return out


def beyond_cutoff_forces(
    positions, charges, cell, alpha: float, r_max: float
) -> torch.Tensor:
    """Coulomb forces (eV/A) from all pairs and images with r > r_max, via the Ewald total."""
    pos = positions.clone().requires_grad_(True)
    r_conv = max(12.0, 6.0 / alpha)  # erfc(alpha r_conv) < 3e-16
    k_cut = 2.0 * alpha * math.sqrt(-math.log(1e-10))
    total = reciprocal_energy_per_atom(
        pos, charges, cell, alpha, k_cut
    ).sum() + realspace_erfc_energy(pos, charges, cell, alpha, r_conv)
    within = realspace_erfc_energy(
        pos, charges, cell, 0.0, r_max
    )  # erfc(0) = 1: bare Coulomb inside r_max
    (grad,) = torch.autograd.grad(COULOMB_CONSTANT_EV_A * (total - within), pos)
    return -grad


def run(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    frames = ase.io.read(args.configs, index=f":{args.max_frames}")
    charge_map = parse_charge_map(args.charges) if args.charges else None
    if args.model:
        from mace_lr.ase import LongRangeCalculator  # noqa: PLC0415

        calc = LongRangeCalculator(
            model_paths=args.model, device=args.device, default_dtype="float64"
        )
    if charge_map is None and args.model is None:
        raise ValueError("give --charges (per element) or --model (predicted charges)")
    beyond, labels, shares = [], [], []
    for atoms in frames:
        if not all(atoms.pbc):
            continue
        pos = torch.tensor(atoms.get_positions(), dtype=torch.float64, device=device)
        cell = torch.tensor(
            np.array(atoms.get_cell()), dtype=torch.float64, device=device
        )
        if charge_map is not None:
            q = torch.tensor(
                [charge_map.get(z, 0.0) for z in atoms.numbers],
                dtype=torch.float64,
                device=device,
            )
        else:
            atoms.calc = calc
            q = torch.tensor(
                calc.get_property("charges", atoms), dtype=torch.float64, device=device
            )
        q = q - q.mean()
        f_beyond = beyond_cutoff_forces(pos, q, cell, args.alpha, args.r_max)
        if args.forces_key in atoms.arrays:
            f_label = atoms.arrays[args.forces_key]
        else:
            try:
                f_label = atoms.get_forces()
            except Exception:  # noqa: BLE001
                f_label = None
        beyond.append(f_beyond.cpu().numpy())
        if f_label is not None:
            labels.append(np.asarray(f_label))
            shares.append(
                float(
                    np.sqrt((f_beyond.cpu().numpy() ** 2).mean())
                    / np.sqrt((np.asarray(f_label) ** 2).mean())
                )
            )
    if not beyond:
        raise ValueError("no fully periodic frames found")
    rms_beyond = (
        float(np.sqrt(np.concatenate(beyond).reshape(-1) ** 2).mean() ** 0.5)
        if False
        else float(np.sqrt((np.concatenate(beyond) ** 2).mean()))
    )
    report = {
        "frames": len(beyond),
        "r_max": args.r_max,
        "rms_force_beyond_cutoff_eV_A": rms_beyond,
    }
    if labels:
        rms_label = float(np.sqrt((np.concatenate(labels) ** 2).mean()))
        report["rms_label_force_eV_A"] = rms_label
        report["headroom_share"] = rms_beyond / rms_label
        report["per_frame_share"] = shares
    print(f"headroom on {report['frames']} periodic frames, r_max = {args.r_max} A:")
    print(f"  RMS Coulomb force from beyond r_max: {rms_beyond:.4f} eV/A")
    if labels:
        print(
            f"  RMS label force: {report['rms_label_force_eV_A']:.4f} eV/A  ->  share beyond cutoff {report['headroom_share']:.2%}"
        )
        print(
            "  (this is the force a cutoff-r_max model cannot represent; deepmd-lr's synthetic benchmark had 17.7 %)"
        )
    return report


def main(argv=None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
