r"""The Ewald reciprocal energy written out from the formula, in NumPy.

Port of deepmd-lr's ``reciprocal_reference`` (``tests/test_lr_term.py``),
extended with the neutralising-background term for charged cells:

.. math::
    E = \frac{2\pi}{V}\sum_{k \neq 0} \frac{e^{-k^2/4\alpha^2}}{k^2}|S(k)|^2
      - \frac{\alpha}{\sqrt{\pi}}\sum_i q_i^2
      - \frac{\pi Q^2}{2\alpha^2 V},
    \qquad S(k) = \sum_i q_i e^{i k\cdot r_i}

Deliberately naive -- an explicit triple loop over Miller indices -- so that
it shares no code with the thing under test. ``n_max`` truncates the k-sum; 14
is converged far below 1e-9 relative for the 10-12 A cells and alpha <= 1 used
in the tests (exp(-k^2/4 alpha^2) < 1e-15 at the truncation).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

#: Independent Coulomb constant literal (eV*A/e^2), deliberately NOT imported
#: from mace_er.units so that a wrong constant there is caught.
K_E_EV_A = 14.399645351950541


def _as_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def reciprocal_reference(
    positions,
    charges,
    cell,
    alpha: float,
    n_max: int = 14,
    background: bool = True,
    prefactor: float = K_E_EV_A,
) -> float:
    """``recip - self - background`` for one cell, in eV (``prefactor=1`` for e^2/A).

    ``positions`` (N, 3) A, ``charges`` (N,) e, ``cell`` (3, 3) with lattice
    vectors as rows; tensors or arrays.
    """
    positions = _as_numpy(positions).reshape(-1, 3)
    charges = _as_numpy(charges).reshape(-1)
    lattice = _as_numpy(cell).reshape(3, 3)
    volume = abs(np.linalg.det(lattice))
    reciprocal = 2.0 * np.pi * np.linalg.inv(lattice).T

    total = 0.0
    for miller in itertools.product(range(-n_max, n_max + 1), repeat=3):
        if miller == (0, 0, 0):
            continue
        k = np.asarray(miller, dtype=float) @ reciprocal
        k_squared = float(k @ k)
        structure = np.sum(charges * np.exp(1j * (positions @ k)))
        total += (
            math.exp(-k_squared / (4.0 * alpha**2)) / k_squared * abs(structure) ** 2
        )
    recip = (2.0 * np.pi / volume) * total
    self_term = (alpha / math.sqrt(math.pi)) * float(np.sum(charges**2))
    total_charge = float(np.sum(charges))
    bg = math.pi * total_charge**2 / (2.0 * alpha**2 * volume) if background else 0.0
    return (recip - self_term - bg) * prefactor
