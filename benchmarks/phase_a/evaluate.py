#!/usr/bin/env python
"""Phase A evaluation (roadmap A.4-A.6): test table, scans and the DP1 decision.

For every arm whose model exists in ``work/<arm>/<arm>.model``:

1. ``mace_lr_eval_configs`` on ``data/test_100.xyz`` (100 held-out frames);
   energy MAE/RMSE per atom raw and **with the constant offset removed**
   (deepmd-lr's convention: a model's total energy carries an arbitrary
   per-element bias no dynamics feels), force MAE/RMSE, ``lr_share_total``;
2. ``results/<arm>_diagnose.json`` (written by ``run_queue.sh``) for shares,
   per-element charges, sign branch and the mesh check;
3. ``mace_lr_wall_scan`` for O-H, O-O, H-H with the training-set floors from
   ``data/MANIFEST.json`` -> ``results/<arm>_wall.{json,png}``;
4. the LR overhead per frame from ``results/time_step.json``.

Then the A.6 decision rule: the reference gate at the chosen depth and the
"markedly worse" test of the best one-layer MACELR against the two-layer one.
Writes ``results/phase_a_table.{md,json}``. Arms that have not finished are
listed as pending; rerun when they are.
"""

# isort: off
import mace_lr  # noqa: F401  -- must come first (sets up mace / e3nn loading)

# isort: on
import argparse
import json
import os
import subprocess
import sys

import ase.io
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
ARMS = {
    "w1_sr": "1 layer, short-range",
    "w1_lr": "1 layer, MACELR (copy_readouts, linear head)",
    "w1_lrmlp": "1 layer, MACELR (mlp [64, 64] head)",
    "w2_sr": "2 layers, short-range",
    "w2_lr": "2 layers, MACELR (copy_readouts)",
}
TWINS = {"w1_lr": "w1_sr", "w1_lrmlp": "w1_sr", "w2_lr": "w2_sr"}
#: deepmd-lr experiments/test_eval/README.md (2026-10, DPA4C, 589/65 split,
#: same 100 test frames, offset removed): (E MAE, E RMSE meV/atom, F MAE, F RMSE eV/A)
REFERENCE = {
    "mae32 (DPA4C-LR)": (0.193, 0.246, 0.0155, 0.0202),
    "sr_mae32 (DPA4C)": (0.173, 0.215, 0.0190, 0.0253),
}
REF_F_RMSE_LR = 0.0202
REF_F_RMSE_SR = 0.0253
GATE = {
    "f_rmse_max": 1.15 * REF_F_RMSE_LR,  # 0.0232 eV/A
    "e_rmse_max": 0.31,  # meV/atom, offset removed
    "f_ratio_lr_sr_max": 0.90,
    "lr_share_total": (0.02, 0.40),
}
MARKEDLY_WORSE = 1.25
GREY_ZONE = 1.15


def eval_arm(arm: str, model: str, work: str, device: str, py: str) -> dict:
    out_xyz = os.path.join(work, arm, "test_100_eval.xyz")
    if not os.path.exists(out_xyz) or os.path.getmtime(out_xyz) < os.path.getmtime(
        model
    ):
        subprocess.run(
            [py, "-m", "mace_lr.cli.eval_configs", "--configs",
             os.path.join(DATA, "test_100.xyz"), "--model", model, "--output", out_xyz,
             "--device", device, "--batch_size", "8"],
            check=True,
        )  # fmt: skip
    frames = ase.io.read(out_xyz, index=":")
    nat = np.array([len(a) for a in frames])
    de = np.array([a.info["MACE_energy"] - a.info["REF_energy"] for a in frames])
    df = np.concatenate(
        [a.arrays["MACE_forces"] - a.arrays["REF_forces"] for a in frames]
    )
    de_pa = de / nat * 1e3
    centred = (de - de.mean()) / nat * 1e3
    row = {
        "frames": len(frames),
        "e_mae_raw": float(np.abs(de_pa).mean()),
        "e_offset": float(de_pa.mean()),
        "e_mae": float(np.abs(centred).mean()),
        "e_rmse": float(np.sqrt((centred**2).mean())),
        "f_mae": float(np.abs(df).mean()),
        "f_rmse": float(np.sqrt((df**2).mean())),
    }
    if "MACE_energy_long_range" in frames[0].info:
        e_lr = np.array([a.info["MACE_energy_long_range"] for a in frames])
        e_tot = np.array([a.info["MACE_energy"] for a in frames])
        row["lr_share_total"] = float(abs(e_lr.mean()) / abs(e_tot.mean()))
        q = np.concatenate([a.arrays["MACE_charges"] for a in frames])
        z = np.concatenate([a.numbers for a in frames])
        row["q_O"] = float(q[z == 8].mean())
        row["q_H"] = float(q[z == 1].mean())
    return row


def scan_arm(arm: str, model: str, device: str, py: str) -> dict | None:
    out = os.path.join(RESULTS, f"{arm}_wall.json")
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(model):
        subprocess.run(
            [py, "-m", "mace_lr.cli.wall_scan", "--model", model, "--configs",
             os.path.join(DATA, "test_100.xyz"), "--floors",
             os.path.join(DATA, "MANIFEST.json"), "--device", device,
             "--json", out, "--png", os.path.join(RESULTS, f"{arm}_wall.png"),
             "--label", f"{arm}: {ARMS[arm]}"],
            check=False,
        )  # fmt: skip
    if not os.path.exists(out):
        return None
    report = json.load(open(out))
    return {
        "verdict": report["verdict"],
        "pairs": {k: v["judgement"]["verdict"] for k, v in report["pairs"].items()},
    }


def decide(rows: dict) -> dict:
    """A.6: one or two layers. Needs w1_lr or w1_lrmlp, and w2_lr."""
    one = [a for a in ("w1_lr", "w1_lrmlp") if a in rows]
    if not one or "w2_lr" not in rows:
        return {"decision": "pending", "reason": "needs a one-layer MACELR and w2_lr"}
    best = min(one, key=lambda a: rows[a]["f_rmse"])
    b, two = rows[best], rows["w2_lr"]
    f_ratio = b["f_rmse"] / two["f_rmse"]
    e_ratio = b["e_rmse"] / two["e_rmse"]
    worse = (
        f_ratio > MARKEDLY_WORSE
        or e_ratio > MARKEDLY_WORSE
        or b["f_rmse"] > REF_F_RMSE_SR
    )
    depth = "two layers + two-hop halo" if worse else "one layer"
    chosen = "w2_lr" if worse else best
    c = rows[chosen]
    twin = rows.get(TWINS[chosen])
    gate = {
        "f_rmse": c["f_rmse"] <= GATE["f_rmse_max"],
        "e_rmse": c["e_rmse"] <= GATE["e_rmse_max"],
        "lr_vs_sr": (
            twin is not None
            and c["f_rmse"] / twin["f_rmse"] <= GATE["f_ratio_lr_sr_max"]
        ),
        "lr_share_total": GATE["lr_share_total"][0]
        <= c.get("lr_share_total", -1)
        <= GATE["lr_share_total"][1],
        "scans": c.get("scan", {}).get("verdict") == "PASS",
    }
    return {
        "decision": depth,
        "best_one_layer": best,
        "f_ratio_1_vs_2": f_ratio,
        "e_ratio_1_vs_2": e_ratio,
        "grey_zone": (not worse) and max(f_ratio, e_ratio) > GREY_ZONE,
        "chosen_arm": chosen,
        "reference_gate": gate,
        "reference_gate_pass": all(gate.values()),
    }


def markdown(rows: dict, timing: dict, decision: dict) -> str:
    lines = [
        "# Phase A: strictly local MACE on water (test set, 100 frames)",
        "",
        "Energies per atom with the constant offset removed (meV/atom), forces eV/Å;",
        "`F/F_sr` is the force RMSE against the same-depth short-range twin.",
        "",
        "| arm | model | E MAE | E RMSE | F MAE | F RMSE | F/F_sr | lr_share_total | q_O / q_H | scans | step f64 (ms) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, desc in ARMS.items():
        t = timing.get(f"{arm}/float64", {})
        step = f"{t['step_s_median'] * 1e3:.0f}" if t else ""
        if arm not in rows:
            lines.append(f"| {arm} | {desc} | pending | | | | | | | | {step} |")
            continue
        r = rows[arm]
        twin = rows.get(TWINS.get(arm, ""), None)
        ratio = f"{r['f_rmse'] / twin['f_rmse']:.3f}" if twin else ""
        share = f"{r['lr_share_total']:.1%}" if "lr_share_total" in r else ""
        q = f"{r['q_O']:+.3f} / {r['q_H']:+.3f}" if "q_O" in r else ""
        scan = r.get("scan")
        scans = (
            ", ".join(f"{k} {v}" for k, v in scan["pairs"].items())
            if scan
            else "not run"
        )
        lines.append(
            f"| {arm} | {desc} | {r['e_mae']:.3f} | {r['e_rmse']:.3f} | {r['f_mae']:.4f} | "
            f"{r['f_rmse']:.4f} | {ratio} | {share} | {q} | {scans} | {step} |"
        )
    for name, (em, er, fm, fr) in REFERENCE.items():
        lines.append(
            f"| ref | {name}¹ | {em:.3f} | {er:.3f} | {fm:.4f} | {fr:.4f} | "
            f"{'0.798' if 'LR' in name else ''} | | | | |"
        )
    lines += [
        "",
        "¹ deepmd-lr `experiments/test_eval/README.md`: DPA4C(-LR), rcut 6 Å, batch 32,",
        "MAE loss, 50k steps, same 589/65 split and the same 100 test frames, offset",
        "removed. BEC for mae32: MAE 0.0381 / RMSE 0.0495 e (Born charges for MACELR",
        "arrive with the roadmap Phase E1 port).",
        "",
        "## Decision (roadmap A.6, DP1)",
        "",
        "```",
        json.dumps(decision, indent=2),
        "```",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", default=os.path.join(HERE, "work"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-scan", dest="scan", action="store_false")
    parser.add_argument("--results", default=RESULTS, help="output directory")
    args = parser.parse_args(argv)
    global RESULTS
    RESULTS = args.results
    py = sys.executable
    os.makedirs(RESULTS, exist_ok=True)
    timing_path = os.path.join(RESULTS, "time_step.json")
    timing = json.load(open(timing_path))["arms"] if os.path.exists(timing_path) else {}
    rows = {}
    for arm in ARMS:
        model = os.path.join(args.work, arm, f"{arm}.model")
        if not os.path.exists(model):
            print(f"{arm}: pending (no {model})")
            continue
        rows[arm] = eval_arm(arm, model, args.work, args.device, py)
        diag = os.path.join(RESULTS, f"{arm}_diagnose.json")
        if os.path.exists(diag):
            d = json.load(open(diag))
            rows[arm]["diagnose"] = {
                k: d.get(k)
                for k in (
                    "lr_share_total",
                    "lr_share_inter",
                    "sign_branch",
                    "mesh_check",
                )
            }
        if args.scan:
            rows[arm]["scan"] = scan_arm(arm, model, args.device, py)
        print(
            f"{arm}: {json.dumps({k: v for k, v in rows[arm].items() if k not in ('diagnose', 'scan')})}"
        )
    if "w1_lr/float64" in timing and "w1_sr/float64" in timing:
        overhead = (
            timing["w1_lr/float64"]["inference_single_frame_ms"]
            - timing["w1_sr/float64"]["inference_single_frame_ms"]
        )
    else:
        overhead = None
    decision = decide(rows)
    table = {
        "rows": rows,
        "reference": REFERENCE,
        "gate": GATE,
        "lr_overhead_inference_ms_192_atoms_f64": overhead,
        "decision": decision,
    }
    with open(os.path.join(RESULTS, "phase_a_table.json"), "w") as fh:
        json.dump(table, fh, indent=2)
    md = markdown(rows, timing, decision)
    with open(os.path.join(RESULTS, "phase_a_table.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
