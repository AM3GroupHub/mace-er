"""T3.4: energy conservation in NVE with the joint model (GPU, slow).

A conservative force field's total-energy drift shrinks with the timestep
(Verlet: fluctuations ~ dt^2, no secular drift); a term whose forces are not
the gradient of its energy leaves a floor that does not. nvalchemiops' PME
culls B-spline weights in the energy but not in the gradient
(docs/conventions.md), so a small floor is expected; the gate allows it:
|drift(0.25 fs)| <= 0.3 |drift(0.5 fs)|  OR  |drift(0.25 fs)| < 0.02 meV/atom/ps,
and |drift(0.5 fs)| <= 1 meV/atom/ps. deepmd-lr measured +10.7 / -0.40 /
-0.005 meV/atom/ps at 1.0 / 0.5 / 0.25 fs with the same library.
"""

from __future__ import annotations

import os

import ase.io
import numpy as np
import pytest
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from mace_lr.ase import LongRangeCalculator
from tests.model_utils import make_model

WATER20 = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "examples",
    "01-bulk",
    "water_20frames.xyz",
)


def _drift(atoms, calc, dt_fs, total_fs):
    atoms = atoms.copy()
    atoms.calc = calc
    MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=np.random.default_rng(0))
    Stationary(atoms)
    dyn = VelocityVerlet(atoms, timestep=dt_fs * units.fs)
    energies, times = [], []
    n_steps = int(round(total_fs / dt_fs))
    for step in range(n_steps + 1):
        if step % 10 == 0:
            energies.append(atoms.get_potential_energy() + atoms.get_kinetic_energy())
            times.append(step * dt_fs / 1000.0)  # ps
        if step < n_steps:
            dyn.run(1)
    slope = np.polyfit(np.array(times), np.array(energies), 1)[0]  # eV/ps
    return slope * 1e3 / len(atoms)  # meV/atom/ps


@pytest.mark.gpu
@pytest.mark.slow
def test_nve_drift_shrinks_with_the_timestep():
    atoms = ase.io.read(WATER20, index=0)  # 192-atom water, 12.43 A
    lr = {
        "reciprocal": {
            "alpha": "auto",
            "method": "pme",
            "mesh_dimensions": [12, 12, 12],
        }
    }
    model = make_model(
        lr_arguments=lr, device="cuda", pair_repulsion=True
    )  # ZBL keeps an untrained PES from fusing atoms
    calc = LongRangeCalculator(models=[model], device="cuda", default_dtype="float64")
    total_fs = 1000.0
    drift_05 = _drift(atoms, calc, 0.5, total_fs)
    drift_025 = _drift(atoms, calc, 0.25, total_fs)
    print(
        f"NVE drift: {drift_05:+.4f} meV/atom/ps at 0.5 fs, {drift_025:+.4f} at 0.25 fs"
    )
    assert abs(drift_05) <= 1.0, drift_05
    assert abs(drift_025) <= 0.3 * abs(drift_05) or abs(drift_025) < 0.02, (
        drift_05,
        drift_025,
    )
