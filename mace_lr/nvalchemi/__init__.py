# SPDX-License-Identifier: LGPL-3.0-or-later
"""GPU molecular dynamics for MACE / MACELR: ported from deepmd-lr's engine.

Source: deepmd-lr ``dev-md`` @ ``3967793``, ``deepmd_lr/nvalchemi``. A
GPU-direct neighbour list (:mod:`.nlist`), domain partitioning with one halo
(:mod:`.partition`; one message-passing layer only), the evaluator and driver,
ASE-style integrators, FIRE optimisers and :class:`Thermo`.
"""
