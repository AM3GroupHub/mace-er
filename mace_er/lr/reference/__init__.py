"""Code-independent oracles for the long-range term.

Nothing in this package imports nvalchemiops, MACE or e3nn.

* :mod:`ewald_torch` -- a batched, differentiable pure-torch k-sum (also the
  ``method="reference"`` backend of the term) plus the Yeh-Berkowitz slab
  correction and the isolated ``erf`` kernel.
* :mod:`realspace_torch` -- the screened real-space ``erfc(alpha r)/r`` lattice
  sum, so that ``real + reciprocal`` can be checked against Madelung constants.

Two further oracles that only the tests use -- an explicit NumPy triple loop
with its own Coulomb constant, and torch-pme -- live in ``tests/oracles``.
"""

from .ewald_torch import (
    batched_reciprocal_energy_per_atom,
    isolated_erf_energy_per_atom,
    k_cutoff_from_accuracy,
    reciprocal_energy_per_atom,
    slab_correction_per_atom,
)
from .realspace_torch import realspace_erfc_energy

__all__ = [
    "batched_reciprocal_energy_per_atom",
    "isolated_erf_energy_per_atom",
    "k_cutoff_from_accuracy",
    "realspace_erfc_energy",
    "reciprocal_energy_per_atom",
    "slab_correction_per_atom",
]
