#!/usr/bin/env python
"""Fit ε∞ to the DFT Born charges, qNEP's way and Cheng's, in each Born form (docs/multipoles.md).

::

    python -u scripts/dipole_born_eps.py --ref-alpha water_bulk_alpha.xyz \\
        u=u/bec.xyz \\
        uiu-iso=uiu-iso/bec.xyz,uiu-iso/alpha.xyz \\
        --json eps_fit.json

Reads the ``predict --born`` files of ``dipole_water_eval.py`` and
``dipole_cheng_born.py`` (raw parts, ``ε∞ = 1``: ``MACE_BEC_q``,
``MACE_BEC_q_pair``, ``MACE_BEC_dq``, ``MACE_BEC_u``, ``MACE_BEC_les``,
``MACE_latent_alphas``) with the reference ``BEC`` they carry, and optionally
a model's α predictions on ``water_bulk_alpha.xyz`` (``MACE_latent_alphas``).

Three forms of the Born tensor, all ``Z_charge + Z_u``:

* ``dPdr``: ``Z_q + Z_dq + Z_u``, ``Z_q`` the local ``∂P/∂r`` (moment form);
* ``pair``: ``Z_q_pair + Z_dq + Z_u``, ``Z_q_pair`` qNEP's Eq. 28;
* ``les``: LES's Berry phase of ``q + Δq`` at the smallest k, plus ``Z_u``.

``Z_dq`` (induced charges, ``-uiqiu`` only) is the Berry phase of ``Δq`` in
the first two forms: ``Δq`` is not local, so it has no pair form.

Two ways to turn raw tensors into physical ones, with ``ε∞`` fitted by least
squares, ``√ε∞ = Σ c Z_DFT:Z / Σ c² Z:Z`` (its sign is the model's sign
branch, which the energy cannot fix):

* ``qnep``: ``Z_phys = √ε∞ Z`` for every frame (qNEP's Eq. 24);
* ``cheng``: ``Z_phys = √(ε∞/(1 + χ)) Z`` with the frame's
  ``χ = Σ tr α_i/3/(ε0 V)`` (Cheng's ``ε_e``); the same as ``qnep`` for a
  model without α.

For each it reports the fitted ``ε∞`` (and the one each element alone would
take), the RMSE at that ``ε∞`` (all components, diagonal, off-diagonal, O
and H) and R² (all, diagonal, off-diagonal); and, as a check against the
earlier tables, the RMSE at ``ε∞ = 1.78`` in Cheng's way. With
``--valid-frames N``, as ``eval_bec.py --fit_configs`` does (docs/evaluation.md),
``ε∞`` is fitted on the first ``N`` frames (validation) and every error is
scored on the rest (test); without it, both use every frame. ``--sum-rule``
removes, frame by frame, the mean of ``Z_q``, ``Z_dq`` and ``Z_u`` first
(``Σ_i Z_q,i = Q I``, the others to zero), as ``born_charges_multipole`` does
by default (the ``predict --born`` files hold the raw tensors). With α
predictions it gives the frame's ``α = c² ε∞ k_e Σ α_i`` (Å³) at each fitted
``ε∞``: mean ``tr α/3`` against DFT's, Pearson r of ``tr α/3`` and of the
pooled anisotropic components, and the ``ε∞`` at which the mean would match
DFT's.
"""

from __future__ import annotations

import argparse
import json
import sys

import ase.io
import numpy as np

KE = 14.399645351950541  # eV A / e^2
EPS0 = 1.0 / (4.0 * np.pi * KE)
FORMS = ("dPdr", "pair", "les")
WAYS = ("qnep", "cheng")
DIAG = np.eye(3, dtype=bool)


def alpha_trace_sum(atoms) -> float | None:
    """``Σ tr α_i / 3`` of the latent α (e·Å²/V), or None for a model without α."""
    if "MACE_latent_alphas" not in atoms.arrays:
        return None
    alpha = atoms.arrays["MACE_latent_alphas"].reshape(len(atoms), -1)
    if alpha.shape[1] == 9:
        return float(np.einsum("icc->", alpha.reshape(-1, 3, 3)) / 3.0)
    return float(alpha.sum())


def chi_of(atoms) -> float:
    trace = alpha_trace_sum(atoms)
    return 0.0 if trace is None else trace / atoms.get_volume() / EPS0


def sum_rule(z: np.ndarray, total: float = 0.0) -> np.ndarray:
    """``z`` ``(N, 3, 3)`` less its mean, so that ``Σ_i z_i = total · I``."""
    return z - (z.sum(0) - total * np.eye(3)) / len(z)


def forms_of(atoms, impose: bool = False) -> dict[str, np.ndarray]:
    """The three forms; with ``impose`` the parts first obey the sum rule."""
    a = atoms.arrays
    get = lambda k: a[k].reshape(len(atoms), 3, 3)  # noqa: E731
    q, dq, u = get("MACE_BEC_q"), get("MACE_BEC_dq"), get("MACE_BEC_u")
    if impose:
        q = sum_rule(q, float(atoms.info.get("total_charge", 0.0)))
        dq, u = sum_rule(dq), sum_rule(u)
    return {
        "dPdr": q + dq + u,
        "pair": get("MACE_BEC_q_pair") + dq + u,
        "les": get("MACE_BEC_les"),
    }


def r2(ref: np.ndarray, pred: np.ndarray) -> float:
    return float(1.0 - np.sum((ref - pred) ** 2) / np.sum((ref - ref.mean()) ** 2))


def rmse(ref: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((ref - pred) ** 2)))


def fit(ref, raw, c, symbols, test=None) -> dict:
    """Least-squares ``√ε∞`` for ``ref ≈ √ε∞ c Z``, and the errors there.

    ``test``, ``(ref, raw, c, symbols)`` of other frames, scores the errors on
    those frames at the ``ε∞`` fitted here; the per-element ``ε∞`` stay fits
    to these frames."""
    z = c[:, None, None] * raw
    root = float(np.sum(ref * z) / np.sum(z * z))
    fit_ref, fit_z, fit_symbols = ref, z, symbols
    if test is not None:
        ref, raw, c, symbols = test
        z = c[:, None, None] * raw
    pred = root * z
    out = {
        "sqrt_eps_inf": abs(root),
        "eps_inf": root**2,
        "sign": float(np.sign(root)),
        "rmse": {
            "all": rmse(ref, pred),
            "diag": rmse(ref[:, DIAG], pred[:, DIAG]),
            "off": rmse(ref[:, ~DIAG], pred[:, ~DIAG]),
        },
        "r2": {
            "all": r2(ref.reshape(-1), pred.reshape(-1)),
            "diag": r2(ref[:, DIAG], pred[:, DIAG]),
            "off": r2(ref[:, ~DIAG], pred[:, ~DIAG]),
        },
        "eps_inf_element": {},
    }
    for el in ("O", "H"):
        s = symbols == el
        out["rmse"][el] = rmse(ref[s], pred[s])
        f = fit_symbols == el
        out["eps_inf_element"][el] = (
            float(np.sum(fit_ref[f] * fit_z[f]) / np.sum(fit_z[f] * fit_z[f])) ** 2
        )
    return out


def born_arrays(frames, impose: bool = False) -> dict:
    """The DFT tensors, the model tensors in each form (raw, or with the sum rule
    imposed), Cheng's ``c`` and the symbols."""
    ref = np.concatenate([f.arrays["BEC"].reshape(-1, 3, 3) for f in frames])
    symbols = np.concatenate([f.get_chemical_symbols() for f in frames])
    raw = {k: [] for k in FORMS}
    c_cheng, check = [], 0.0
    for f in frames:
        for k, z in forms_of(f, impose).items():
            raw[k].append(z)
        total = f.arrays["MACE_BEC"].reshape(-1, 3, 3)
        check = max(check, float(np.abs(forms_of(f)["dPdr"] - total).max()))
        c_cheng.append(np.full(len(f), 1.0 / np.sqrt(1.0 + chi_of(f))))
    return {
        "ref": ref,
        "raw": {k: np.concatenate(v) for k, v in raw.items()},
        "c_cheng": np.concatenate(c_cheng),
        "symbols": symbols,
        "check": check,
    }


def score_born(frames, valid_frames: int | None = None, impose: bool = False) -> dict:
    if valid_frames is not None and not 0 < valid_frames < len(frames):
        raise SystemExit(f"--valid-frames must be in 1..{len(frames) - 1}")
    a = born_arrays(frames if valid_frames is None else frames[:valid_frames], impose)
    t = a if valid_frames is None else born_arrays(frames[valid_frames:], impose)
    has_alpha = alpha_trace_sum(frames[0]) is not None
    ways = ["qnep"] + (["cheng"] if has_alpha else [])
    c_of = lambda d, way: (  # noqa: E731
        np.ones_like(d["c_cheng"]) if way == "qnep" else d["c_cheng"]
    )
    out = {
        "atoms": int(len(a["ref"])),
        "test_atoms": None if valid_frames is None else int(len(t["ref"])),
        "valid_frames": valid_frames,
        "sum_rule": impose,
        "dPdr_vs_MACE_BEC_max": max(a["check"], t["check"]),
        "has_alpha": has_alpha,
    }
    out["chi_mean"] = float(np.mean(1.0 / a["c_cheng"] ** 2 - 1.0))
    for form in FORMS:
        out[form] = {
            way: fit(
                a["ref"],
                a["raw"][form],
                c_of(a, way),
                a["symbols"],
                None
                if t is a
                else (t["ref"], t["raw"][form], c_of(t, way), t["symbols"]),
            )
            for way in ways
        }
        ref, z = t["ref"], np.sqrt(1.78) * t["c_cheng"][:, None, None] * t["raw"][form]
        sign = 1.0 if np.sum((ref - z) ** 2) <= np.sum((ref + z) ** 2) else -1.0
        out[form]["rmse_at_1.78_cheng"] = rmse(ref, sign * z)
    return out


def score_alpha(ref_frames, pred_frames, born: dict) -> dict:
    """α at each fitted ε∞: means, correlations, and the ε∞ that matches DFT's mean."""
    upper = np.triu_indices(3)
    ref_iso, ref_aniso, totals, chis = [], [], [], []
    for ref, pred in zip(ref_frames, pred_frames, strict=True):
        alpha = pred.arrays["MACE_latent_alphas"].reshape(len(pred), -1)
        total = (
            alpha.reshape(-1, 3, 3).sum(0)
            if alpha.shape[1] == 9
            else alpha.sum() * np.eye(3)
        )
        totals.append(KE * total)
        chis.append(chi_of(pred))
        target = np.asarray(ref.info["alpha"], dtype=float).reshape(3, 3)
        t = np.trace(target) / 3.0
        ref_iso.append(t)
        ref_aniso.extend((target - t * np.eye(3))[upper])
    totals, chis = np.array(totals), np.array(chis)
    ref_iso, ref_aniso = np.array(ref_iso), np.array(ref_aniso)
    out = {
        "frames": len(ref_iso),
        "ref_mean_A3": float(ref_iso.mean()),
        "chi_mean": float(chis.mean()),
    }
    for way in WAYS:
        c2 = np.ones_like(chis) if way == "qnep" else 1.0 / (1.0 + chis)
        frame = c2[:, None, None] * totals  # α at ε∞ = 1
        iso = np.trace(frame, axis1=1, axis2=2) / 3.0
        aniso = np.concatenate(
            [(a - np.trace(a) / 3.0 * np.eye(3))[upper] for a in frame]
        )
        row = {
            "pearson_iso": float(np.corrcoef(ref_iso, iso)[0, 1]),
            "pearson_aniso": float(np.corrcoef(ref_aniso, aniso)[0, 1])
            if np.any(aniso)
            else None,
            "eps_inf_matching_mean": float(ref_iso.mean() / iso.mean()),
            "mean_A3_at_1.78": float(1.78 * iso.mean()),
            "mean_A3": {},
        }
        for form in FORMS:
            fitted = born[form].get(way, born[form]["qnep"])["eps_inf"]
            row["mean_A3"][form] = float(fitted * iso.mean())
        out[way] = row
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("files", nargs="+", help="label=bec.xyz[,alpha.xyz]")
    p.add_argument("--ref-alpha", help="water_bulk_alpha.xyz (needed with alpha files)")
    p.add_argument("--json")
    p.add_argument(
        "--valid-frames",
        type=int,
        help="fit ε∞ on the first N frames, score the rest (main's protocol)",
    )
    p.add_argument(
        "--sum-rule",
        action="store_true",
        help="impose the acoustic sum rule on Z_q, Z_dq and Z_u first",
    )
    a = p.parse_args()
    if a.ref_alpha is None and any("," in item.split("=", 1)[-1] for item in a.files):
        p.error(
            "an alpha file was given: --ref-alpha (DFT's polarizabilities) is needed with it"
        )
    ref_alpha = ase.io.read(a.ref_alpha, index=":") if a.ref_alpha else None
    report = {}
    for item in a.files:
        label, paths = item.split("=", 1)
        bec, _, alpha = paths.partition(",")
        r = score_born(ase.io.read(bec, index=":"), a.valid_frames, a.sum_rule)
        if alpha:
            r["alpha"] = score_alpha(ref_alpha, ase.io.read(alpha, index=":"), r)
        report[label] = r
    print(
        "eps_inf fitted to the DFT Born charges; RMSE (e) all (diag, off) [O, H]; R2 all (diag, off)"
        + (
            ""
            if a.valid_frames is None
            else f"; fit on frames 0..{a.valid_frames - 1}, scored on the rest"
        )
    )
    for label, r in report.items():
        print(
            f"{label}  (atoms {r['atoms']}, mean chi {r['chi_mean']:.3f}, dPdr vs MACE_BEC {r['dPdr_vs_MACE_BEC_max']:.1e})"
        )
        for form in FORMS:
            for way, f in r[form].items():
                if way not in WAYS:
                    continue
                e, q = f["rmse"], f["r2"]
                print(
                    f"  {form:5s} {way:6s} eps_inf {f['eps_inf']:.3f} (sqrt {f['sqrt_eps_inf']:.3f}; "
                    f"O {f['eps_inf_element']['O']:.3f}, H {f['eps_inf_element']['H']:.3f}), sign {f['sign']:+.0f}: "
                    f"{e['all']:.4f} ({e['diag']:.4f}, {e['off']:.4f}) [{e['O']:.4f}, {e['H']:.4f}]; "
                    f"R2 {q['all']:.4f} ({q['diag']:.4f}, {q['off']:.4f})"
                )
            print(
                f"  {form:5s} at 1.78, Cheng's way: {r[form]['rmse_at_1.78_cheng']:.4f}"
            )
        if "alpha" in r:
            al = r["alpha"]
            for way in WAYS:
                w = al[way]
                aniso = (
                    "-" if w["pearson_aniso"] is None else f"{w['pearson_aniso']:.3f}"
                )
                means = ", ".join(f"{k} {v:.1f}" for k, v in w["mean_A3"].items())
                print(
                    f"  alpha {way:6s} r iso {w['pearson_iso']:.3f}, aniso {aniso}; mean tr/3 (DFT "
                    f"{al['ref_mean_A3']:.1f}) at 1.78 {w['mean_A3_at_1.78']:.1f}, at fitted: {means}; "
                    f"eps_inf matching the mean {w['eps_inf_matching_mean']:.3f}"
                )
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(report, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
