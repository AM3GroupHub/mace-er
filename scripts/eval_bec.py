#!/usr/bin/env python
"""Born effective charges of a MACELR model against DFPT labels in an extxyz file.

For every frame the per-atom tensors are assembled from the autograd Jacobian
of the raw charges (``mace_lr.model.born.born_charges_reference``, any depth),
put on the chemically conventional sign branch (the sign on which the most
electronegative element present has a negative mean Born trace over the whole
file -- never a sign taken from the labels; the charge-mean rule the engine
uses is reported alongside, it fails for a head with near-zero static charges), scaled by ``sqrt(eps_inf)`` and
compared with the ``BEC`` column (nine components per atom, polarization index
first). ``--eps_inf`` is a number, or ``dfpt`` to read each frame's electronic
dielectric tensor from ``info["epsilon"]`` and use trace/3. The least-squares
scale is printed as a diagnostic only. Usage::

    python scripts/eval_bec.py water_ft.model H2O_valid_BEC.xyz --eps_inf dfpt
    python scripts/eval_bec.py water_ft.model H2O_valid_BEC.xyz --eps_inf 1.78 --observable pair

A model whose receptive field reaches past half the cell is evaluated on the
smallest cubic repetition that fits and read off its first image.
"""

from __future__ import annotations

import argparse
import json
import math

import ase.io
import numpy as np
import torch
from ase.data import chemical_symbols

from mace_lr.fitting.charge import PAULING_ELECTRONEGATIVITY, unflip_sign_for_reporting
from mace_lr.io import data_loader, load_model
from mace_lr.model.born import BORN_REFERENCE_OBSERVABLES, born_charges_reference


def diag_mask() -> np.ndarray:
    return np.eye(3, dtype=bool)


def repetition(model, atoms) -> int:
    reach = 2.0 * float(model.num_interactions) * float(model.r_max)
    cell = atoms.cell.array
    volume = abs(np.linalg.det(cell))
    heights = [
        volume / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3]))
        for k in range(3)
        if atoms.pbc[k]
    ]
    if not heights:
        return 1
    return max(1, math.ceil(reach / min(heights) + 1e-9))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("xyz")
    parser.add_argument(
        "--eps_inf",
        default="dfpt",
        help="a number, or 'dfpt' (per-frame trace/3 of info['epsilon'])",
    )
    parser.add_argument(
        "--observable", default="flux", choices=BORN_REFERENCE_OBSERVABLES
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float64")
    parser.add_argument("--index", default=":")
    parser.add_argument("--bec_key", default="BEC")
    parser.add_argument("--rows_per_backward", type=int, default=16)
    parser.add_argument(
        "--arrays", help="write predictions, labels and charges to this .npz"
    )
    args = parser.parse_args()
    torch.set_default_dtype(getattr(torch, args.dtype))
    model = load_model(args.model, device=args.device, dtype=args.dtype)
    frames = ase.io.read(args.xyz, index=args.index)
    if not isinstance(frames, list):
        frames = [frames]
    predictions, labels, charges, eps = [], [], [], []
    for atoms in frames:
        n = len(atoms)
        rep = repetition(model, atoms)
        cell = atoms.repeat((rep,) * 3) if rep > 1 else atoms
        if args.eps_inf == "dfpt":
            eps.append(
                float(
                    np.trace(
                        np.asarray(atoms.info["epsilon"], dtype=float).reshape(3, 3)
                    )
                    / 3
                )
            )
        else:
            eps.append(float(args.eps_inf))
        born = born_charges_reference(
            model,
            cell,
            n_atoms=n,
            rows_per_backward=args.rows_per_backward,
            observable=args.observable,
        )
        predictions.append(born)
        labels.append(
            np.asarray(atoms.arrays[args.bec_key], dtype=float).reshape(n, 3, 3)
        )
        # the projected charges of the first image, for the sign rule
        batch = next(iter(data_loader(model, [cell], batch_size=1))).to(args.device)
        out = model(batch.to_dict(), training=False, compute_force=False)
        charges.append(out["charges"][:n].detach().cpu().numpy())
    pred, ref = np.array(predictions), np.array(labels)
    charge = np.array(charges)
    numbers = np.concatenate([a.numbers for a in frames])
    flat_q = charge.reshape(-1)
    present = sorted(set(numbers.tolist()))
    # Sign branch. The charge-mean rule (the engine's charge_sign="auto") is
    # unreliable for a head whose static charges are tiny; the Born trace of
    # the most electronegative element is a far stronger signal of the same
    # branch (negative for the anion-like element), so it decides here, and
    # the charge-mean rule is reported for comparison.
    charge_sign, _ = unflip_sign_for_reporting(
        torch.as_tensor(flat_q), torch.as_tensor(numbers)
    )
    most = max(present, key=lambda z: PAULING_ELECTRONEGATIVITY.get(z, 0.0))
    trace = pred[..., diag_mask()].mean(-1).reshape(-1)[numbers == most].mean()
    sign = -1.0 if trace > 0 else 1.0
    scale = np.sqrt(np.array(eps))[:, None, None, None]
    z = sign * scale * pred
    err = z - ref
    diag = diag_mask()
    fit = float((pred * ref).sum() / (pred * pred).sum())
    report = {
        "frames": len(frames),
        "observable": args.observable,
        "eps_inf": args.eps_inf,
        "sign": sign,
        "sign_rule": f"mean Born trace of {chemical_symbols[most]} negative",
        "charge_mean_rule_sign": charge_sign,
        "rmse_all": float(np.sqrt((err**2).mean())),
        "mae_all": float(abs(err).mean()),
        "rmse_diagonal": float(np.sqrt((err[..., diag] ** 2).mean())),
        "rmse_off_diagonal": float(np.sqrt((err[..., ~diag] ** 2).mean())),
        "pearson_r_diagonal": float(
            np.corrcoef(ref[..., diag].ravel(), z[..., diag].ravel())[0, 1]
        ),
        "acoustic_residual_rms_per_atom": float(
            np.sqrt((pred.sum(1) ** 2).mean()) / pred.shape[1]
        ),
        "diagnostic_fitted_eps_inf": fit * fit,
        "diagnostic_fitted_rmse": float(np.sqrt(((fit * pred - ref) ** 2).mean())),
        "per_element": {},
    }
    numbers_f = numbers.reshape(len(frames), -1)
    for zn in present:
        m = numbers_f == zn
        a, b = ref[m][:, diag].ravel(), z[m][:, diag].ravel()
        slope, intercept = np.polyfit(a, b, 1)
        report["per_element"][chemical_symbols[zn]] = {
            "diagonal_slope": float(slope),
            "diagonal_intercept": float(intercept),
            "rmse_all": float(np.sqrt(((z[m] - ref[m]) ** 2).mean())),
            "mean_charge": float(sign * flat_q[numbers == zn].mean()),
        }
    print(json.dumps(report, indent=1))
    if args.arrays:
        np.savez_compressed(
            args.arrays,
            born=z,
            born_native=pred,
            reference=ref,
            charge=sign * charge,
            eps_inf=np.array(eps),
            numbers=numbers_f,
        )


if __name__ == "__main__":
    main()
