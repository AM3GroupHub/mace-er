"""``mace_lr_wall_scan``: compress one pair in a real frame and judge the wall.

The protocol of deepmd-lr's ``experiments/zbl/tmp_wall/wall_curve.py``: take
the first atom ``i`` of species A in the frame, its nearest (minimum-image)
neighbour ``j`` of species B, and move ``j`` along the bond so that
``|r_ij|`` runs over ``start → stop`` in ``n`` points. Record, relative to the
unmodified frame, the total energy, its short-/long-range split and the
charges of ``i`` and ``j``. Works for MACELR and plain (ScaleShift)MACE models.

Criteria on the **sub-floor region** (``r`` below the pair's data floor,
``--floors``; the whole scan below the starting bond length when no floor is
known), each PASS/FAIL:

* C1 monotone: ``dE(r_{k+1}) − dE(r_k) ≥ −mono_tol`` (radii decreasing);
* C2 repulsive: ``dE(r_min) > 0`` and ``≥ 0.5 ×`` the scaled ZBL pair energy
  difference ``s·[V_ZBL(r_min) − V_ZBL(r_0)]`` (``s`` = the head's
  ``scale_shift.scale``, which multiplies MACE's ZBL term);
* C3 long-range bounded: ``|dE_lr| ≤ max(0.5 |dE_total|, 1 eV)``;
* C4 charges bounded: ``|q| ≤ 2 e`` and ``|q − q_0| ≤ 1 e`` for ``i`` and ``j``;
* C5 finite everywhere.

Pair spec: ``A-B:start:stop:n`` (Å). Writes JSON (``--json``) and an optional
symlog PNG (``--png``) with the scaled-ZBL curve; exit status 1 on any FAIL.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

import ase.io
import numpy as np
import torch

import mace_lr  # noqa: F401
from mace_lr.ase import LongRangeCalculator

DEFAULT_PAIRS = ("O-H:1.0:0.45:23", "O-O:2.8:1.0:37", "H-H:1.6:0.5:23")
MONO_TOL = 1e-3  # eV
Q_ABS_MAX = 2.0
Q_SHIFT_MAX = 1.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--configs", required=True, help="xyz file holding the frame")
    parser.add_argument("--index", type=int, default=0, help="frame index")
    parser.add_argument("--pairs", nargs="*", default=list(DEFAULT_PAIRS))
    parser.add_argument(
        "--floors",
        default=None,
        help="JSON with per-pair data floors: {'O-H': 0.87, ...}, {'O-H': {'min': ..}} "
        "or a MANIFEST.json with 'train_pair_floors_A'; inline JSON is accepted",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--default_dtype", choices=["float32", "float64"], default="float64"
    )
    parser.add_argument("--head", default=None)
    parser.add_argument("--mono_tol", type=float, default=MONO_TOL)
    parser.add_argument("--json", default=None)
    parser.add_argument("--png", default=None)
    parser.add_argument("--label", default=None, help="name used in the plot title")
    return parser


def parse_pair(spec: str) -> tuple[str, str, np.ndarray]:
    try:
        name, start, stop, n = spec.split(":")
        a, b = name.split("-")
        return a, b, np.linspace(float(start), float(stop), int(n))
    except ValueError as exc:
        raise ValueError(f"pair spec must be A-B:start:stop:n, got {spec!r}") from exc


def load_floors(spec: str | None) -> dict[str, float]:
    if not spec:
        return {}
    try:
        raw = json.loads(spec)
    except json.JSONDecodeError:
        with open(spec) as fh:
            raw = json.load(fh)
    raw = raw.get("train_pair_floors_A", raw)
    floors = {}
    for key, value in raw.items():
        floors[key] = float(value["min"] if isinstance(value, dict) else value)
        a, b = key.split("-")
        floors.setdefault(f"{b}-{a}", floors[key])
    return floors


def pick_pair(frame, a: str, b: str) -> tuple[int, int, np.ndarray]:
    sym = np.array(frame.get_chemical_symbols())
    candidates_i = np.where(sym == a)[0]
    if len(candidates_i) == 0:
        raise ValueError(f"no {a} atom in the frame")
    i = int(candidates_i[0])
    js = np.where(sym == b)[0]
    js = js[js != i]
    if len(js) == 0:
        raise ValueError(f"no {b} partner in the frame")
    j = int(js[frame.get_distances(i, js, mic=True).argmin()])
    v = frame.get_distance(i, j, mic=True, vector=True)
    return i, j, v


def zbl_pair_energy(model, z_i: int, z_j: int, r: np.ndarray) -> np.ndarray | None:
    """MACE's ZBL energy of one pair (both directed edges), unscaled, eV."""
    fn = getattr(model, "pair_repulsion_fn", None)
    if fn is None:
        return None
    from mace.modules.radial import PolynomialCutoff  # noqa: PLC0415

    with torch.no_grad():
        x = torch.as_tensor(r, dtype=torch.float64)
        c = fn.c.detach().double().cpu()
        a = (
            float(fn.a_prefactor)
            * 0.529
            / (z_i ** float(fn.a_exp) + z_j ** float(fn.a_exp))
        )
        ra = x / a
        phi = (
            c[0] * torch.exp(-3.2 * ra)
            + c[1] * torch.exp(-0.9423 * ra)
            + c[2] * torch.exp(-0.4028 * ra)
            + c[3] * torch.exp(-0.2016 * ra)
        )
        v = 14.3996 * z_i * z_j / x * phi
        r_cut = float(fn.covalent_radii[z_i] + fn.covalent_radii[z_j])
        env = PolynomialCutoff.calculate_envelope(
            x, torch.tensor(r_cut, dtype=torch.float64), fn.p.double().cpu()
        )
        return (v * env).numpy()  # 2 directed edges x 0.5


def head_scale(model, head: str | None) -> float:
    scale = model.scale_shift.scale.detach().reshape(-1)
    heads = list(getattr(model, "heads", ["Default"]))
    idx = heads.index(head) if head in heads else 0
    return float(scale[idx if scale.numel() > 1 else 0])


def scan(calc, frame, i: int, j: int, v: np.ndarray, radii: np.ndarray) -> dict:
    r0 = float(np.linalg.norm(v))
    lr = calc.is_long_range

    def evaluate(atoms):
        atoms.calc = calc
        e = float(atoms.get_potential_energy())
        sr = float(calc.results.get("energy_short_range", e)) if lr else e
        elr = float(calc.results.get("energy_long_range", 0.0)) if lr else 0.0
        q = calc.results.get("charges") if lr else None
        qi = float(q[i]) if q is not None else math.nan
        qj = float(q[j]) if q is not None else math.nan
        fmax = float(np.abs(calc.results["forces"]).max())
        return e, sr, elr, qi, qj, fmax

    e0, sr0, lr0, qi0, qj0, _ = evaluate(frame.copy())
    rows = []
    for r in radii:
        atoms = frame.copy()
        atoms.positions[j] = atoms.positions[i] + v / r0 * r
        e, sr, elr, qi, qj, fmax = evaluate(atoms)
        rows.append((e - e0, sr - sr0, elr - lr0, qi, qj, fmax))
    arr = np.array(rows)
    return {
        "bond": r0,
        "r": radii.tolist(),
        "total": arr[:, 0].tolist(),
        "sr": arr[:, 1].tolist(),
        "lr": arr[:, 2].tolist(),
        "q_i": arr[:, 3].tolist(),
        "q_j": arr[:, 4].tolist(),
        "fmax": arr[:, 5].tolist(),
        "q_i0": qi0,
        "q_j0": qj0,
        "long_range": lr,
    }


def judge(
    result: dict, floor: float | None, zbl: np.ndarray | None, mono_tol: float
) -> dict:
    r = np.asarray(result["r"])
    total = np.asarray(result["total"])
    lr = np.asarray(result["lr"])
    limit = floor if floor is not None else result["bond"]
    sub = r < limit
    out: dict[str, Any] = {
        "floor": floor,
        "region_below": limit,
        "n_points": int(sub.sum()),
    }
    if sub.sum() < 2:
        out["verdict"] = "FAIL"
        out["reason"] = "fewer than two scan points below the floor; extend the scan"
        return out
    # order by decreasing r so the scan runs inward
    order = np.argsort(-r[sub])
    rs, es, ls = r[sub][order], total[sub][order], lr[sub][order]
    steps = np.diff(es)
    finite = all(
        np.isfinite(np.asarray(result[k])[sub]).all()
        for k in ("total", "sr", "lr", "fmax")
    )
    c1 = bool(finite and steps.min() >= -mono_tol)
    r_min, e_min = float(rs[-1]), float(es[-1])
    zbl_ref = None
    if zbl is not None:
        zr = np.asarray(zbl)
        zbl_ref = float(zr[sub][order][-1])
    c2 = bool(finite and e_min > 0 and (zbl_ref is None or e_min >= 0.5 * zbl_ref))
    c3 = bool(finite and np.all(np.abs(ls) <= np.maximum(0.5 * np.abs(es), 1.0)))
    if result["long_range"]:
        qi = np.asarray(result["q_i"])[sub]
        qj = np.asarray(result["q_j"])[sub]
        q_ok = (
            np.isfinite(qi).all()
            and np.isfinite(qj).all()
            and np.abs(qi).max() <= Q_ABS_MAX
            and np.abs(qj).max() <= Q_ABS_MAX
            and np.abs(qi - result["q_i0"]).max() <= Q_SHIFT_MAX
            and np.abs(qj - result["q_j0"]).max() <= Q_SHIFT_MAX
        )
        c4 = bool(q_ok)
        out["max_abs_q"] = float(max(np.abs(qi).max(), np.abs(qj).max()))
    else:
        c4 = True
    out.update(
        {
            "C1_monotone": c1,
            "C1_worst_step_eV": float(steps.min()),
            "C2_repulsive": c2,
            "dE_at_r_min_eV": e_min,
            "r_min": r_min,
            "scaled_zbl_at_r_min_eV": zbl_ref,
            "C3_lr_bounded": c3,
            "max_abs_dE_lr_eV": float(np.abs(ls).max()),
            "C4_charges_bounded": c4,
            "C5_finite": bool(finite),
        }
    )
    out["verdict"] = "PASS" if all((c1, c2, c3, c4, finite)) else "FAIL"
    return out


def plot(report: dict, path: str, title: str) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    pairs = report["pairs"]
    fig, axes = plt.subplots(
        1,
        len(pairs),
        figsize=(4.4 * len(pairs), 3.8),
        facecolor="#fcfcfb",
        squeeze=False,
    )
    for ax, (name, entry) in zip(axes[0], pairs.items(), strict=True):
        res = entry["scan"]
        r = np.asarray(res["r"])
        ax.plot(r, res["total"], color="#2a78d6", lw=2, label="total")
        if res["long_range"]:
            ax.plot(r, res["sr"], color="#1baf7a", lw=1.4, label="short-range")
            ax.plot(r, res["lr"], color="#eb6834", lw=1.4, ls="--", label="long-range")
        if entry.get("scaled_zbl") is not None:
            ax.plot(
                r,
                entry["scaled_zbl"],
                color="#52514e",
                lw=1,
                ls=":",
                label="scaled ZBL",
            )
        ax.set_yscale("symlog", linthresh=1.0)
        ax.axhline(0, color="#c3c2b7", lw=0.8)
        ax.axvline(res["bond"], color="#c3c2b7", lw=0.8, ls=":")
        if entry["judgement"]["floor"] is not None:
            ax.axvline(entry["judgement"]["floor"], color="#d62a2a", lw=0.8, ls="--")
        ax.invert_xaxis()
        ax.set_title(
            f"{name}  {entry['judgement']['verdict']}", loc="left", fontsize=10
        )
        ax.set_xlabel("pair distance (Å)")
        ax.grid(True, color="#e8e7e2", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("ΔE (eV, symlog)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)


def run(args: argparse.Namespace) -> dict:
    frame = ase.io.read(args.configs, index=args.index)
    if args.head is not None:
        frame.info["head"] = args.head
    calc = LongRangeCalculator(
        model_paths=args.model, device=args.device, default_dtype=args.default_dtype
    )
    model = calc.models[0]
    scale = head_scale(model, args.head)
    floors = load_floors(args.floors)
    report: dict[str, Any] = {
        "model": args.model,
        "configs": args.configs,
        "index": args.index,
        "scale": scale,
        "long_range": calc.is_long_range,
        "pairs": {},
    }
    for spec in args.pairs:
        a, b, radii = parse_pair(spec)
        name = f"{a}-{b}"
        i, j, v = pick_pair(frame, a, b)
        res = scan(calc, frame, i, j, v, radii)
        z_i, z_j = int(frame.numbers[i]), int(frame.numbers[j])
        zbl = zbl_pair_energy(model, z_i, z_j, np.concatenate([radii, [res["bond"]]]))
        scaled = None
        if zbl is not None:
            scaled = (scale * (zbl[:-1] - zbl[-1])).tolist()
        verdict = judge(res, floors.get(name), scaled, args.mono_tol)
        report["pairs"][name] = {
            "spec": spec,
            "atoms": [i, j],
            "scan": res,
            "scaled_zbl": scaled,
            "judgement": verdict,
        }
        j_ = verdict
        print(
            f"{name}: bond {res['bond']:.3f} A, floor {j_['floor']}, "
            f"{j_.get('n_points', 0)} pts below -> {j_['verdict']}"
            + (
                f"  (C1 {j_['C1_monotone']} worst {j_['C1_worst_step_eV']:+.3g} eV, "
                f"C2 {j_['C2_repulsive']} dE {j_['dE_at_r_min_eV']:+.3g} vs ZBL "
                f"{j_['scaled_zbl_at_r_min_eV']}, C3 {j_['C3_lr_bounded']}, "
                f"C4 {j_['C4_charges_bounded']}, C5 {j_['C5_finite']})"
                if "C1_monotone" in j_
                else f"  ({j_.get('reason')})"
            )
        )
    report["verdict"] = (
        "PASS"
        if all(p["judgement"]["verdict"] == "PASS" for p in report["pairs"].values())
        else "FAIL"
    )
    print(f"overall: {report['verdict']}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
    if args.png:
        plot(report, args.png, args.label or args.model)
    return report


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    report = run(args)
    sys.exit(0 if report["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
