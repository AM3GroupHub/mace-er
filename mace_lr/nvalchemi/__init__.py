# SPDX-License-Identifier: LGPL-3.0-or-later
"""GPU molecular dynamics for MACE / MACELR: ported from deepmd-lr's engine.

Source: deepmd-lr ``dev-md`` @ ``3967793``, ``deepmd_lr/nvalchemi``. A
GPU-direct neighbour list (:mod:`.nlist`), domain partitioning with one halo
(:mod:`.partition`; two or more partitions need a receptive field of one
``r_max``: one layer, or local blocks for layers 2+), the evaluator and driver
(one backward per partition), ASE-style integrators (:mod:`.md`), FIRE and
L-BFGS relaxations (:mod:`.optimize`) and :class:`Thermo`.

    from ase import units
    from mace_lr.nvalchemi import Langevin, build_evaluator, read_structure

    atoms = read_structure("water.xyz")
    ev = build_evaluator("water.model", atoms)          # one GPU, any depth
    md = Langevin(ev, atoms, 0.5 * units.fs, temperature_K=300,
                  friction=0.01 / units.fs)
    md.run(1000)
"""

from mace_lr.nvalchemi.driver import (
    evaluate_partitioned,
    partition_graph,
    to_numpy,
)
from mace_lr.nvalchemi.evaluator import (
    DistributedEvaluator,
    atomic_masses,
)
from mace_lr.nvalchemi.md import (
    MTKNPH,
    MTKNPT,
    Langevin,
    MDInstabilityError,
    MolecularDynamics,
    NoseHooverChainNVT,
    VelocityRescaling,
    VelocityVerlet,
)
from mace_lr.nvalchemi.model_api import EngineModel, as_engine_model, load_model
from mace_lr.nvalchemi.optimize import (
    FIRE,
    FIRE2,
    LBFGS,
    RelaxationError,
)
from mace_lr.nvalchemi.partition import (
    Partition,
    partition_system,
)
from mace_lr.nvalchemi.setup import (
    build_evaluator,
    read_structure,
)
from mace_lr.nvalchemi.thermo import (
    Thermo,
)

__all__ = [
    "DistributedEvaluator",
    "EngineModel",
    "FIRE",
    "FIRE2",
    "LBFGS",
    "Langevin",
    "MDInstabilityError",
    "MTKNPH",
    "MTKNPT",
    "MolecularDynamics",
    "NoseHooverChainNVT",
    "Partition",
    "RelaxationError",
    "Thermo",
    "VelocityRescaling",
    "VelocityVerlet",
    "as_engine_model",
    "atomic_masses",
    "build_evaluator",
    "evaluate_partitioned",
    "load_model",
    "partition_graph",
    "partition_system",
    "read_structure",
    "to_numpy",
]
