# SPDX-License-Identifier: LGPL-3.0-or-later
"""GPU molecular dynamics for MACE / MACELR: ported from deepmd-lr's engine.

Source: deepmd-lr ``dev-md`` @ ``3967793``, ``deepmd_lr/nvalchemi``. A
GPU-direct neighbour list (:mod:`.nlist`), domain partitioning with one halo
(:mod:`.partition`; one message-passing layer only), the evaluator and driver,
ASE-style integrators, FIRE optimisers and :class:`Thermo`.
"""

from mace_lr.nvalchemi.driver import evaluate_partitioned, to_numpy  # noqa: E402
from mace_lr.nvalchemi.evaluator import (  # noqa: E402
    DistributedEvaluator,
    atomic_masses,
)
from mace_lr.nvalchemi.model_api import (  # noqa: E402
    EngineModel,
    as_engine_model,
    load_model,
)
from mace_lr.nvalchemi.partition import partition_system  # noqa: E402
from mace_lr.nvalchemi.setup import build_evaluator, read_structure  # noqa: E402

__all__ = [
    "DistributedEvaluator",
    "EngineModel",
    "as_engine_model",
    "atomic_masses",
    "build_evaluator",
    "evaluate_partitioned",
    "load_model",
    "partition_system",
    "read_structure",
    "to_numpy",
]
