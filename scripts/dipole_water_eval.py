#!/usr/bin/env python
"""Score a water model against Cheng's DFT Born charges and polarizabilities (docs/multipoles.md).

Two steps, so that a model of Cheng's own code goes through the same scoring::

    # mace-er model -> predictions in Cheng's layout
    python -u scripts/dipole_water_eval.py predict --model water.model \\
        --configs h2o_bec.xyz --output bec_pred.xyz --born
    python -u scripts/dipole_water_eval.py predict --model water.model \\
        --configs water_bulk_alpha.xyz --output alpha_pred.xyz
    # Cheng's model: his eval_configs.py --compute_bec writes MACE_BEC, MACE_latent_alphas
    python -u scripts/dipole_water_eval.py score --ref-bec h2o_bec.xyz --pred-bec bec_pred.xyz \\
        --ref-alpha water_bulk_alpha.xyz --pred-alpha alpha_pred.xyz --eps-inf 1.78 --json out.json

``predict`` writes ``MACE_energy``, ``MACE_forces`` and per atom ``MACE_BEC``
(9 numbers: this model's Born tensor ``Z_q + Z_dq + Z_u``, raw, ``eps_inf =
1``, with ``Z_q`` the ``∂P/∂r`` moment form), ``MACE_BEC_les`` (LES's form) and,
for a model with α, ``MACE_latent_alphas`` (9 numbers or 1). With ``--born``
it also writes the parts, ``MACE_BEC_q``, ``MACE_BEC_q_pair`` (``main``'s
pair form), ``MACE_BEC_dq``, ``MACE_BEC_u`` and ``MACE_BEC_les_q`` (the
charge part of LES's form, ``Z_les − Z_u``), and the latent moments
``MACE_latent_charges``, ``MACE_latent_dipoles`` (u + Δu),
``MACE_induced_charges`` and ``MACE_latent_kappas`` where the model has them.
``score --ref-ef --pred-ef`` gives
MACE's test-table RMSEs at full precision. For the Born charges it follows Cheng's
``bec_result_alpha.py`` and ``extract.py``: per frame ``χ = Σ tr α / 3 /
(ε0 V)``, ``ε_e = ε∞/(1 + χ)``; Born charges times ``√ε_e`` (a global sign,
which the energy cannot fix, chosen to fit the reference), α_sys =
``ε_e k_e Σ α_i`` in A³. For a ``MACE_BEC`` of 18 numbers (Cheng's charge and
dipole parts) the two are summed, as his script does.

α is scored by Pearson r over frames of the isotropic part ``tr α/3`` and of
the anisotropic part, the six independent components of ``α − (tr α/3) I``
pooled; the paper's exact definition for Fig. 2c-d is not in its
repository.
"""

from __future__ import annotations

# isort: off
import mace  # noqa: F401  -- sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; must stay first

# isort: on
import argparse
import json
import sys

import ase.io
import numpy as np

KE = 14.399645351950541  # eV A / e^2
EPS0 = 1.0 / (4.0 * np.pi * KE)


def predict(args) -> None:
    import torch

    from mace_er.ase import LongRangeCalculator
    from mace_er.io import load_model
    from mace_er.model.born import born_charges_multipole

    model = load_model(args.model, device=args.device)
    calc = LongRangeCalculator(
        models=[model], device=args.device, default_dtype=args.default_dtype
    )
    frames = ase.io.read(args.configs, index=":")
    for k, atoms in enumerate(frames):
        atoms.calc = calc
        atoms.info["MACE_energy"] = float(atoms.get_potential_energy())
        atoms.arrays["MACE_forces"] = np.asarray(calc.results["forces"])
        if "atomic_polarizability" in calc.results:
            alpha = np.asarray(calc.results["atomic_polarizability"])
            atoms.arrays["MACE_latent_alphas"] = alpha.reshape(len(atoms), -1)
        if args.born:
            n = len(atoms)
            z = born_charges_multipole(model, atoms, form="moment")
            atoms.arrays["MACE_BEC"] = z["Z"].reshape(n, 9)
            atoms.arrays["MACE_BEC_les"] = z["Z_les"].reshape(n, 9)
            for key, part in (
                ("q", z["Z_q"]),
                ("q_pair", z["Z_q_pair"]),
                ("dq", z["Z_dq"]),
                ("u", z["Z_u"]),
                ("les_q", z["Z_les"] - z["Z_u"]),
            ):
                atoms.arrays[f"MACE_BEC_{key}"] = part.reshape(n, 9)
            res = calc.results
            atoms.arrays["MACE_latent_charges"] = np.asarray(res["charges"])
            u = np.zeros((n, 3))
            for key in ("dipoles", "induced_dipoles"):
                if key in res:
                    u = u + np.asarray(res[key])
            atoms.arrays["MACE_latent_dipoles"] = u
            for key, name in (
                ("induced_charges", "MACE_induced_charges"),
                ("kappa", "MACE_latent_kappas"),
            ):
                if key in res:
                    atoms.arrays[name] = np.asarray(res[key]).reshape(n)
        atoms.calc = None
        if (k + 1) % 50 == 0:
            print(f"{k + 1} frames", flush=True)
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    ase.io.write(args.output, frames, format="extxyz")
    print(f"wrote {args.output}")


def epsilon_e(atoms, eps_inf: float) -> float:
    """``ε∞/(1 + χ)``; a model without α (``-u``) has χ = 0, so ``ε∞``."""
    if "MACE_latent_alphas" not in atoms.arrays:
        return eps_inf
    alpha = atoms.arrays["MACE_latent_alphas"]
    trace = (
        np.einsum("icc->", alpha.reshape(-1, 3, 3)) / 3.0
        if alpha.reshape(len(atoms), -1).shape[1] == 9
        else alpha.sum()
    )
    chi = trace / atoms.get_volume() / EPS0
    return eps_inf / (1.0 + chi)


def metrics(ref: np.ndarray, pred: np.ndarray) -> dict:
    err = ref - pred
    var = np.sum((ref - ref.mean()) ** 2)
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1.0 - np.sum(err**2) / var) if var > 0 else float("nan"),
    }


def reference_energy_forces(atoms) -> tuple[float, np.ndarray]:
    """The DFT labels, wherever ASE put them (``energy=`` and ``forces`` go to a calculator)."""
    if atoms.calc is not None:
        return float(atoms.get_potential_energy()), atoms.get_forces()
    return float(atoms.info["energy"]), atoms.arrays["forces"]


def score_energy_forces(ref_path, pred_path) -> dict:
    """MACE's test-table numbers: RMSE of ``E/N`` (meV/atom) and of the force components (meV/A)."""
    refs = ase.io.read(ref_path, index=":")
    preds = ase.io.read(pred_path, index=":")
    de, df = [], []
    for ref, pred in zip(refs, preds, strict=True):
        energy, forces = reference_energy_forces(ref)
        de.append((energy - float(pred.info["MACE_energy"])) / len(ref))
        df.append((forces - pred.arrays["MACE_forces"]).reshape(-1))
    de, df = 1e3 * np.array(de), 1e3 * np.concatenate(df)
    return {
        "frames": len(de),
        "rmse_e_meV_per_atom": float(np.sqrt(np.mean(de**2))),
        "mae_e_meV_per_atom": float(np.mean(np.abs(de))),
        "rmse_f_meV_per_A": float(np.sqrt(np.mean(df**2))),
        "mae_f_meV_per_A": float(np.mean(np.abs(df))),
    }


def score_bec(ref_path, pred_path, eps_inf, key) -> dict:
    refs = ase.io.read(ref_path, index=":")
    preds = ase.io.read(pred_path, index=":")
    ref_z, pred_z = [], []
    for ref, pred in zip(refs, preds, strict=True):
        z = pred.get_array(key)
        z = z.reshape(len(pred), -1, 9).sum(axis=1)  # Cheng's (charge, dipole) parts
        pred_z.append(z.reshape(-1, 3, 3) * np.sqrt(epsilon_e(pred, eps_inf)))
        ref_z.append(ref.get_array("BEC").reshape(-1, 3, 3))
    ref_z, pred_z = np.concatenate(ref_z), np.concatenate(pred_z)
    sign = (
        1.0 if np.sum((ref_z - pred_z) ** 2) <= np.sum((ref_z + pred_z) ** 2) else -1.0
    )
    pred_z = sign * pred_z
    diag = np.eye(3, dtype=bool)
    return {
        "sign": sign,
        "all": metrics(ref_z.reshape(-1), pred_z.reshape(-1)),
        "diagonal": metrics(ref_z[:, diag].reshape(-1), pred_z[:, diag].reshape(-1)),
        "off_diagonal": metrics(
            ref_z[:, ~diag].reshape(-1), pred_z[:, ~diag].reshape(-1)
        ),
        "atoms": int(ref_z.shape[0]),
    }


def score_alpha(ref_path, pred_path, eps_inf) -> dict:
    refs = ase.io.read(ref_path, index=":")
    preds = ase.io.read(pred_path, index=":")
    ref_iso, pred_iso, ref_aniso, pred_aniso = [], [], [], []
    upper = np.triu_indices(3)
    for ref, pred in zip(refs, preds, strict=True):
        alpha = pred.arrays["MACE_latent_alphas"]
        total = (
            alpha.reshape(-1, 3, 3).sum(0)
            if alpha.reshape(len(pred), -1).shape[1] == 9
            else alpha.sum() * np.eye(3)
        )
        total = total * KE * epsilon_e(pred, eps_inf)
        target = np.asarray(ref.info["alpha"], dtype=float).reshape(3, 3)
        for a, iso, aniso in (
            (total, pred_iso, pred_aniso),
            (target, ref_iso, ref_aniso),
        ):
            t = np.trace(a) / 3.0
            iso.append(t)
            aniso.extend((a - t * np.eye(3))[upper])
    ref_iso, pred_iso = np.array(ref_iso), np.array(pred_iso)
    ref_aniso, pred_aniso = np.array(ref_aniso), np.array(pred_aniso)
    return {
        "frames": len(ref_iso),
        "isotropic": {
            "pearson_r": float(np.corrcoef(ref_iso, pred_iso)[0, 1]),
            "mean_ref_A3": float(ref_iso.mean()),
            "mean_pred_A3": float(pred_iso.mean()),
        },
        "anisotropic": {"pearson_r": float(np.corrcoef(ref_aniso, pred_aniso)[0, 1])},
    }


def score(args) -> None:
    report = {"eps_inf": args.eps_inf}
    if args.pred_ef:
        report["test"] = score_energy_forces(args.ref_ef, args.pred_ef)
    if args.pred_bec:
        for key in args.bec_keys:
            report[f"bec[{key}]"] = score_bec(
                args.ref_bec, args.pred_bec, args.eps_inf, key
            )
    if args.pred_alpha:
        report["alpha"] = score_alpha(args.ref_alpha, args.pred_alpha, args.eps_inf)
    print(json.dumps(report, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--configs", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--born", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--default_dtype", default="float64")
    p.set_defaults(run=predict)
    s = sub.add_parser("score")
    s.add_argument("--ref-ef", help="test set with DFT energies and forces")
    s.add_argument("--pred-ef")
    s.add_argument("--ref-bec")
    s.add_argument("--pred-bec")
    s.add_argument("--bec-keys", nargs="+", default=["MACE_BEC"])
    s.add_argument("--ref-alpha")
    s.add_argument("--pred-alpha")
    s.add_argument("--eps-inf", type=float, default=1.78)
    s.add_argument("--json")
    s.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
