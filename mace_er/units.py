"""Unit constants fixed for the whole project (docs/conventions.md).

nvalchemiops and the pure-torch oracles work in e^2/A (Coulomb constant 1);
everything the model returns is in eV, A, e.
"""

#: Coulomb constant k_e = 1 / (4 pi eps_0) in eV*A/e^2.
#:
#: Equal to ``ase.units.Hartree * ase.units.Bohr`` in ASE's default unit system
#: (CODATA 2014). deepmd's ``ELECTROSTATIC_CONVERSION`` differs by 2e-10
#: relative, torch-pme's ``eV_A`` (CODATA 2018) by 8.8e-9 -- physically
#: immaterial; this value is kept for comparability with deepmd-lr and is
#: pinned against ``ase.units`` at 1e-12 by ``tests/test_lr_term.py``.
COULOMB_CONSTANT_EV_A = 14.399645351950541
