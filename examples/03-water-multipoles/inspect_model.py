#!/usr/bin/env python
"""What a multipole model gives for one water frame: energy, charges, dipoles,
polarizabilities, the system polarizability and the Born charges.

::

    python inspect_model.py water_uiu_smoke.model ../01-bulk/water_20frames.xyz --eps-inf 1.78

``--eps-inf`` (experiment's n² = 1.78 for water by default) turns the latent
polarizability into the physical one; the Born charges printed are raw
(ε∞ = 1), as ``born_charges_multipole`` returns them.
"""

from __future__ import annotations

import argparse

import ase.io
import numpy as np

from mace_lr.ase import LongRangeCalculator
from mace_lr.model.born import born_charges_multipole

KE = 14.399645351950541  # eV Å / e²


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model")
    p.add_argument("configs")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--eps-inf", type=float, default=1.78)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    atoms = ase.io.read(args.configs, index=args.index)
    calc = LongRangeCalculator(
        model_paths=args.model, device=args.device, eps_inf=args.eps_inf
    )
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    r = calc.results
    oxygen, hydrogen = atoms.numbers == 8, atoms.numbers == 1
    print(f"{len(atoms)} atoms, energy {energy:.4f} eV")
    print(
        f"latent charges: O {r['charges'][oxygen].mean():+.3f} e, H {r['charges'][hydrogen].mean():+.3f} e"
    )
    print(
        f"|u| (latent dipoles): mean {np.linalg.norm(r['dipoles'], axis=1).mean():.4f} e·Å"
    )
    alpha = np.asarray(r["atomic_polarizability"]).reshape(len(atoms), -1)
    trace = alpha[:, [0, 4, 8]].mean(1) if alpha.shape[1] == 9 else alpha[:, 0]
    print(
        f"tr α_i/3 (latent): O {KE * trace[oxygen].mean():.3f} Å³, H {KE * trace[hydrogen].mean():.3f} Å³"
    )
    print(f"chi {float(r['chi']):.4f}, eps_e {float(r['eps_e']):.4f}")
    pol = np.asarray(r["polarizability"]).reshape(3, 3)
    print(
        f"system polarizability tr/3: {np.trace(pol) / 3:.2f} Å³ ({np.trace(pol) / 3 / (len(atoms) // 3):.3f} Å³ per molecule)"
    )

    z = born_charges_multipole(calc.models[0], atoms)
    diag = np.einsum("iaa->i", z["Z"]) / 3
    print(
        f"Born charges (raw), tr Z/3: O {diag[oxygen].mean():+.3f} e, H {diag[hydrogen].mean():+.3f} e"
    )
    print(
        f"parts, tr/3 for O: Z_q {np.einsum('iaa->i', z['Z_q'])[oxygen].mean() / 3:+.3f}, Z_u {np.einsum('iaa->i', z['Z_u'])[oxygen].mean() / 3:+.3f} e"
    )
    print(f"acoustic sum rule: |Σ_i Z_i| max {np.abs(z['Z'].sum(0)).max():.1e} e")


if __name__ == "__main__":
    main()
