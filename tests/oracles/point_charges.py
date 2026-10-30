"""Point-charge systems the long-range tests share.

``random_neutral`` draws from its own seeded NumPy generator, so a seed gives
the same charges in every test file; ``nacl`` is the rocksalt lattice whose
Coulomb energy is known in closed form through ``MADELUNG_NACL``.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

DT = torch.float64
#: Madelung constant of rocksalt, referred to the nearest-neighbour distance.
MADELUNG_NACL = 1.7475645946331821


def random_neutral(n=16, box=12.0, seed=0, device="cpu", charge=0.0):
    """``n`` uniform positions in a ``box`` cube and normal charges summing to
    ``charge``: ``(pos (n, 3), q (n,), cell (3, 3))``."""
    rng = np.random.default_rng(seed)
    pos = torch.tensor(rng.uniform(0.0, box, size=(n, 3)), dtype=DT, device=device)
    q = rng.normal(size=n)
    q = q - q.mean() + charge / n
    cell = torch.eye(3, dtype=DT, device=device) * box
    return pos, torch.tensor(q, dtype=DT, device=device), cell


def nacl(reps=2, a=2.0, device="cpu"):
    """Rocksalt lattice with nearest-neighbour distance a / 2 and alternating unit charges."""
    pos, q = [], []
    for s in itertools.product(range(reps), repeat=3):
        for i, j, k in itertools.product(range(2), repeat=3):
            pos.append([(s[0] + i / 2) * a, (s[1] + j / 2) * a, (s[2] + k / 2) * a])
            q.append(1.0 if (i + j + k) % 2 == 0 else -1.0)
    return (
        torch.tensor(pos, dtype=DT, device=device),
        torch.tensor(q, dtype=DT, device=device),
        torch.eye(3, dtype=DT, device=device) * (a * reps),
    )
