#!/usr/bin/env python
"""Born effective charges of a MACELR model against DFT, with the ``eps_inf`` fit.

The engine's Born tensors (``compute_born``) are evaluated at ``eps_inf = 1``
on the chemically conventional sign branch (``charge_sign="auto"``) and
compared with the ``BEC`` column of the xyz (DFT, ``(N, 9)`` row-major
``Z[a, b]``) as ``Z~ = s Z`` with ``s = sqrt(eps_inf)``. deepmd-lr's protocol
(``experiments/test_eval/{fit_eps_inf,eval_test}.py``):

* ``--fit_configs`` (the validation set) fits ``s`` by least squares over every
  frame, atom and component, ``s = sum(Z Z_DFT) / sum(Z Z)``, and the test
  set is evaluated at that ``eps_inf = s^2``;
* ``--eps_inf`` values (deepmd-lr's IR runs used 3.108) are evaluated too.

Reported per set: MAE / RMSE over all components, on the diagonal and off it,
the isotropic ``tr(Z)/3`` per element for model and DFT, and the acoustic sum
rule ``|sum_i Z_i|``. ::

    python scripts/eval_bec.py --model water.model --configs H2O_BEC.xyz \
        --fit_configs H2O_RPBE-D3_valid_BEC.xyz --eps_inf 3.108 --json bec.json
"""

from __future__ import annotations

import argparse
import json

import ase.io
import numpy as np

from mace_lr.io import load_model
from mace_lr.nvalchemi import build_evaluator


def born_tensors(model, frames, device: str) -> tuple[np.ndarray, float]:
    """``(nf, N, 3, 3)`` raw Born tensors (``eps_inf = 1``) and the sign used."""
    ev = build_evaluator(
        model, frames[0], device=device, compute_born=True, eps_inf=1.0
    )
    out = []
    for atoms in frames:
        if not np.allclose(atoms.cell.array, ev.cell):
            ev.set_cell(atoms.cell.array)
        ev(atoms.positions)
        out.append(np.array(ev.results["born_charge"], dtype=np.float64))
    return np.array(out), float(ev.charge_sign)


def reference(frames) -> np.ndarray:
    nat = len(frames[0])
    return np.array([a.arrays["BEC"].reshape(nat, 3, 3) for a in frames])


def errors(z: np.ndarray, z_ref: np.ndarray, symbols: np.ndarray) -> dict:
    d = z - z_ref
    eye = np.eye(3, dtype=bool)
    out = {"mae": float(np.abs(d).mean()), "rmse": float(np.sqrt((d**2).mean()))}
    for tag, m in (("diag", eye), ("offdiag", ~eye)):
        out[f"{tag}_mae"] = float(np.abs(d[..., m]).mean())
        out[f"{tag}_rmse"] = float(np.sqrt((d[..., m] ** 2).mean()))
    for el in sorted(set(symbols.tolist())):
        sel = symbols == el
        out[f"iso_{el}"] = float(np.trace(z[:, sel], axis1=2, axis2=3).mean() / 3)
        out[f"iso_{el}_dft"] = float(
            np.trace(z_ref[:, sel], axis1=2, axis2=3).mean() / 3
        )
    out["asr_max"] = float(np.abs(z.sum(axis=1)).max())
    return out


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--configs", required=True, help="xyz with a BEC column")
    parser.add_argument("--fit_configs", help="validation xyz the eps_inf fit uses")
    parser.add_argument(
        "--eps_inf", type=float, action="append", default=[],
        help="also report at this eps_inf (repeatable)",
    )  # fmt: skip
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    model = load_model(args.model, device=args.device)
    index = ":" if args.max_frames is None else f":{args.max_frames}"
    frames = ase.io.read(args.configs, index=index)
    symbols = np.array(frames[0].get_chemical_symbols())
    z_raw, sign = born_tensors(model, frames, args.device)
    z_ref = reference(frames)
    result: dict = {
        "model": args.model,
        "configs": args.configs,
        "n_frames": len(frames),
        "n_atoms": len(frames[0]),
        "charge_sign": sign,
        "at_eps_inf": {},
    }
    if args.fit_configs:
        fit_frames = ase.io.read(args.fit_configs, index=index)
        zf_raw, _ = born_tensors(model, fit_frames, args.device)
        zf_ref = reference(fit_frames)
        s = float((zf_raw * zf_ref).sum() / (zf_raw * zf_raw).sum())
        result["fit"] = {
            "configs": args.fit_configs,
            "n_frames": len(fit_frames),
            "sqrt_eps_inf": s,
            "eps_inf": s * s,
            "errors_at_fit": errors(
                s * zf_raw, zf_ref, np.array(fit_frames[0].get_chemical_symbols())
            ),
        }
        if "epsilon" in fit_frames[0].info:
            eps_dft = np.array(
                [
                    np.trace(np.reshape(a.info["epsilon"], (3, 3))) / 3
                    for a in fit_frames
                ]
            )
            result["fit"]["dft_epsilon_mean"] = float(eps_dft.mean())
        result["at_eps_inf"]["fit"] = {
            "eps_inf": s * s,
            **errors(s * z_raw, z_ref, symbols),
        }
    for eps in args.eps_inf:
        result["at_eps_inf"][f"{eps:g}"] = {
            "eps_inf": eps,
            **errors(np.sqrt(eps) * z_raw, z_ref, symbols),
        }
    if not result["at_eps_inf"]:
        result["at_eps_inf"]["1"] = {"eps_inf": 1.0, **errors(z_raw, z_ref, symbols)}
    for name, r in result["at_eps_inf"].items():
        print(
            f"{name:>6}: eps_inf {r['eps_inf']:.3f}  BEC MAE {r['mae']:.4f}  RMSE {r['rmse']:.4f} e"
            f"  (diag {r['diag_mae']:.4f} / off {r['offdiag_mae']:.4f})  ASR {r['asr_max']:.1e}"
        )
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(result, fh, indent=2)
    return result


if __name__ == "__main__":
    main()
