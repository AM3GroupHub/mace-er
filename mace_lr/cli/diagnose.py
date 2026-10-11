"""``mace_lr_diagnose``: the "what to watch" numbers of a trained MACELR.

For a model and an xyz file it reports the two long-range shares
(``lr_share_total = |mean E_lr| / |mean E_total|``, deepmd-lr's
``compare_models.py`` normalisation, and ``lr_share_inter = |Σ E_lr| /
|Σ inter_e|``), the latent charges per element (mean, std of |q|) and which
sign branch the head landed on, the alpha safety margin ``erfc(alpha r_max)``,
the time per frame, and -- with ``--check-mesh`` -- the PME error against the
explicit Ewald sum *on the model's actual mesh*, which is the only valid mesh
check (the error is non-monotonic in the mesh size). Exit status 1 if the mesh
check fails (rel > 1e-4).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import ase.data
import ase.io
import torch
from mace.tools import torch_tools

import mace_lr  # noqa: F401
from mace_lr.fitting.charge import unflip_sign_for_reporting
from mace_lr.io import data_loader, load_model
from mace_lr.model import MACELR

MESH_CHECK_TOL = 1e-4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--configs", required=True, help="xyz frames to evaluate")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--default_dtype", choices=["float32", "float64"], default="float64"
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_frames", type=int, default=50)
    parser.add_argument("--head", type=str, default=None)
    parser.add_argument("--total_charge_key", type=str, default="total_charge")
    parser.add_argument(
        "--check-mesh",
        dest="check_mesh",
        action="store_true",
        default=False,
        help="compare PME with the explicit Ewald sum on the model's mesh",
    )
    parser.add_argument(
        "--json", type=str, default=None, help="write the report here as JSON"
    )
    return parser


def _evaluate(model, loader, device):
    totals, lr, inter, charges, numbers, n_atoms = [], [], [], [], [], []
    envelope_min = None
    t0 = time.perf_counter()
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.to_dict(), compute_force=False)
        if getattr(model, "lr_charge_envelope", None) is not None:
            pos, ei = batch["positions"], batch["edge_index"]
            lengths = torch.linalg.vector_norm(
                pos[ei[1]] - pos[ei[0]] + batch["shifts"], dim=1, keepdim=True
            )
            w = model.envelope_factors(lengths, batch["node_attrs"], ei)
            w_min = float(w.min())
            envelope_min = w_min if envelope_min is None else min(envelope_min, w_min)
        totals.append(out["energy"].detach().cpu())
        lr.append(out["lr_energy"].detach().cpu())
        inter.append(out["interaction_energy"].detach().cpu())
        charges.append(out["charges"].detach().cpu())
        z = model.atomic_numbers[batch["node_attrs"].argmax(dim=1)].cpu()
        numbers.append(z)
        n_atoms.append((batch.ptr[1:] - batch.ptr[:-1]).cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return (
        torch.cat(totals),
        torch.cat(lr),
        torch.cat(inter),
        torch.cat(charges),
        torch.cat(numbers),
        torch.cat(n_atoms),
        elapsed,
        envelope_min,
    )


def run(args: argparse.Namespace) -> dict:
    torch_tools.set_default_dtype(args.default_dtype)
    device = torch_tools.init_device(args.device)
    model = load_model(args.model, device=args.device, dtype=args.default_dtype)
    if not isinstance(model, MACELR):
        raise ValueError(f"{args.model} is a {type(model).__name__}, not a MACELR")
    atoms_list = ase.io.read(args.configs, index=f":{args.max_frames}")
    loader = data_loader(
        model,
        atoms_list,
        head=args.head,
        total_charge_key=args.total_charge_key,
        batch_size=args.batch_size,
    )
    total, lr, inter, charges, numbers, n_atoms, elapsed, envelope_min = _evaluate(
        model, loader, device
    )

    report: dict = {
        "model": args.model,
        "frames": len(atoms_list),
        "alpha": model.lr_settings.alpha,
        "r_max": float(model.r_max),
        "erfc_alpha_rmax": math.erfc(model.lr_settings.alpha * float(model.r_max)),
        "reciprocal": model.lr_settings.reciprocal,
        "charge_net": model.lr_settings.charge_net.to_dict(),
        "lr_share_total": float(lr.mean().abs() / total.mean().abs()),
        "lr_share_inter": float(lr.sum().abs() / inter.sum().abs().clamp_min(1e-12)),
        "lr_energy_per_atom_meV": float((lr / n_atoms).mean() * 1e3),
        "seconds_per_frame": elapsed / len(atoms_list),
        "charge_filter": model.effective_charge_filter,
        "fraction_zero_charges": float((charges == 0).double().mean()),
    }
    sign, q_report = unflip_sign_for_reporting(charges, numbers)
    report["sign_branch"] = (
        "conventional" if sign > 0 else "flipped (reported charges multiplied by -1)"
    )
    per_element = {}
    for z in sorted(set(numbers.tolist())):
        qz = q_report[numbers == z]
        per_element[ase.data.chemical_symbols[z]] = {
            "mean_q": float(qz.mean()),
            "std_q": float(qz.std(unbiased=False)) if qz.numel() > 1 else 0.0,
            "mean_abs_q": float(qz.abs().mean()),
            "count": int(qz.numel()),
        }
    report["charges_per_element"] = per_element
    if envelope_min is not None:
        report["charge_envelope"] = {
            "bounds_r_cov": [float(v) for v in model.lr_charge_envelope],
            "min_factor": envelope_min,
        }
    bound = getattr(model, "charge_bound", "linear")
    if bound != "linear":
        q_s = float(model.lr_charge_bound_scale)
        report["charge_bound"] = {
            "kind": bound,
            "scale_e": q_s,
            "max_abs_q_over_scale": float(charges.abs().max()) / q_s,
        }

    if args.check_mesh:
        if model.lr_settings.reciprocal.get("method") != "pme":
            report["mesh_check"] = {
                "skipped": f"method is {model.lr_settings.reciprocal.get('method')}"
            }
        else:
            saved = dict(model.lr_settings.reciprocal)
            model.set_long_range(method="ewald", accuracy=1e-8)
            _, lr_ewald, *_ = _evaluate(model, loader, device)
            model.set_long_range(**{k: v for k, v in saved.items() if k != "alpha"})
            rel = float(((lr - lr_ewald).abs() / lr_ewald.abs().clamp_min(1e-12)).max())
            report["mesh_check"] = {
                "max_rel_pme_vs_ewald": rel,
                "tolerance": MESH_CHECK_TOL,
                "pass": rel <= MESH_CHECK_TOL,
                "mesh": saved.get("mesh_dimensions")
                or f"spacing {saved.get('mesh_spacing')} A",
            }
    _print(report)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2, default=str)
    return report


def _print(report: dict) -> None:
    print(f"MACELR diagnostics for {report['model']} on {report['frames']} frames")
    print(
        f"  alpha {report['alpha']}  r_max {report['r_max']}  erfc(alpha r_max) = {report['erfc_alpha_rmax']:.2e}"
        + ("  (WARNING > 1e-3)" if report["erfc_alpha_rmax"] > 1e-3 else "")
    )
    print(f"  reciprocal: {report['reciprocal']}")
    print(
        f"  lr_share_total {report['lr_share_total']:.3%}   lr_share_inter {report['lr_share_inter']:.3%}   "
        f"E_lr/atom {report['lr_energy_per_atom_meV']:+.2f} meV   {report['seconds_per_frame'] * 1e3:.1f} ms/frame"
    )
    if report.get("charge_filter") is not None:
        print(
            f"  charge filter {report['charge_filter']}: "
            f"{report['fraction_zero_charges']:.1%} of the charges are exactly zero"
        )
    print(f"  sign branch: {report['sign_branch']}")
    if "charge_envelope" in report:
        ce = report["charge_envelope"]
        print(
            f"  charge envelope {ce['bounds_r_cov']} r_cov: smallest factor on the data = "
            f"{ce['min_factor']:.4f}"
            + (
                "  (WARNING < 1: the envelope acts inside this data; lower x_hi)"
                if ce["min_factor"] < 1.0
                else ""
            )
        )
    if "charge_bound" in report:
        cb = report["charge_bound"]
        print(
            f"  charge bound {cb['kind']} q_s {cb['scale_e']:g} e: max|q| / q_s = "
            f"{cb['max_abs_q_over_scale']:.2f}"
            + (
                "  (WARNING > 0.5: the bound is tight for this data)"
                if cb["max_abs_q_over_scale"] > 0.5
                else ""
            )
        )
    for sym, stats in report["charges_per_element"].items():
        print(
            f"    {sym:>2s}: mean q {stats['mean_q']:+.4f}  std {stats['std_q']:.4f}  mean|q| {stats['mean_abs_q']:.4f}  (n={stats['count']})"
        )
    if "mesh_check" in report:
        mc = report["mesh_check"]
        if "skipped" in mc:
            print(f"  mesh check skipped: {mc['skipped']}")
        else:
            print(
                f"  mesh check ({mc['mesh']}): max rel |PME - Ewald| = {mc['max_rel_pme_vs_ewald']:.2e} "
                f"({'PASS' if mc['pass'] else 'FAIL'}, tolerance {mc['tolerance']:.0e})"
            )


def main(argv=None) -> None:
    report = run(build_parser().parse_args(argv))
    if "mesh_check" in report and not report["mesh_check"].get("pass", True):
        sys.exit(1)


if __name__ == "__main__":
    main()
