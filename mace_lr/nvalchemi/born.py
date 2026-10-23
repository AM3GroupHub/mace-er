# SPDX-License-Identifier: LGPL-3.0-or-later
"""Born effective charges and the field force, for the MD engine.

Ported from deepmd-lr (``dev-md`` @ ``3967793``, ``deepmd_lr/born.py``):
:func:`screening_factor`, :func:`edge_born_response` (``index_add_`` in place
of DeePMD-kit's ``segment_sum``) and :func:`field_force`.

Two per-atom observables are assembled from the same edge gradients
``g_e = d raw_dst(e) / d r_e`` (``r_e`` the engine's ``edge_vec``,
``r_src - r_dst``), taken from **one** VJP of the summed raw charges, which
is exact only when an atom's raw charge depends on its own edges alone (one
MACE interaction layer):

``observable="flux"`` -- the derivative of the cell dipole ``sum_j q_j r_j``
with respect to ``r_i`` (what DFPT's ``Z*`` is, and the ``k -> 0`` limit of
LES's periodic-polarization derivative):

.. math:: Z_{i,\\alpha\\beta} = q_i\\,\\delta_{\\alpha\\beta}
    - \\sum_{e:\\,src(e)=i} r_{e\\alpha} g_{e\\beta}
    = q_i\\,\\delta_{\\alpha\\beta}
    + \\sum_j (r_j - r_i)_\\alpha\\,\\partial \\tilde q_j/\\partial r_{i\\beta}

(how every neighbour's charge moves when atom ``i`` moves). Its acoustic
sum ``sum_i Z_i - Q I = -sum_i (r_i - r_mean) (x) S_i``, ``S_i = sum_j
d q~_j / d r_i``, is the term the global charge projection would add; it is
not translation invariant, hence left out, and is small for a head whose
raw total barely depends on the positions.

``observable="pair"`` -- the symmetrised pair response of qNEP / deepmd-lr
(the historical default here):

.. math:: Z_{i,\\alpha\\beta} = q_i\\,\\delta_{\\alpha\\beta}
    + \\tfrac12 \\sum_{e:\\,dst(e)=i} r_{e\\alpha} g_{e\\beta}
    - \\tfrac12 \\sum_{e:\\,src(e)=i} r_{e\\alpha} g_{e\\beta}

which averages the flux term with its mirror (how ``i``'s own charge moves
when its neighbours move). It satisfies the acoustic sum rule identically but
is **not** the dipole derivative: the half it discards,
``1/2 sum_j (r_j - r_i) (x) (d q~_j/d r_i - d q~_i/d r_j)``, is ~0.1 e rms for
trained water heads and species dependent, which is why a least-squares
``eps_inf`` of about 3 (instead of water's 1.8) was needed to bring it near
DFPT. Kept for comparison with deepmd-lr and older results.

Both are even under ``r -> -r`` (``g`` flips with it), so MACE's opposite
edge convention does not change them as long as ``g`` is taken with respect
to the same buffer as ``r``; the flux form does depend on which end of an
edge is the atom whose charge the edge feeds (``dst``), which
``tests/test_born.py`` pins against the autograd Jacobian.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import torch

__all__ = [
    "BORN_OBSERVABLES",
    "check_born_observable",
    "edge_born_response",
    "field_force",
    "screening_factor",
]

#: ``"flux"``: the dipole derivative; ``"pair"``: deepmd-lr's symmetrised pair response.
BORN_OBSERVABLES = ("pair", "flux")


def check_born_observable(observable: Any) -> str:
    """Validate a Born observable name (see the module docstring)."""
    if observable not in BORN_OBSERVABLES:
        raise ValueError(
            f"born_observable must be one of {BORN_OBSERVABLES}, got {observable!r}"
        )
    return str(observable)


def screening_factor(eps_inf: Any) -> float:
    r"""``sqrt(eps_inf)``: model charges to screened charges (reporting only)."""
    if isinstance(eps_inf, bool) or not isinstance(eps_inf, Real):
        raise TypeError(f"eps_inf must be a positive finite number, got {eps_inf!r}")
    value = float(eps_inf)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"eps_inf must be positive and finite, got {eps_inf!r}; the vacuum "
            "value is 1.0 and a physical high-frequency dielectric constant is "
            "at least that."
        )
    return math.sqrt(value)


def edge_born_response(
    g, vec, edge_index, edge_mask, n_node: int, observable: str = "pair"
) -> torch.Tensor:
    """The edge half of the Born tensor per node, ``(n_node, 3, 3)``.

    ``observable="flux"``: each directed edge contributes ``-r (x) g`` to its
    source (the dipole derivative). ``"pair"``: ``+1/2 r (x) g`` to its
    destination and ``-1/2 r (x) g`` to its source (the symmetrised pair
    response). Padding edges are masked out.
    """
    check_born_observable(observable)
    g = g * edge_mask[:, None].to(g.dtype)
    outer = vec[:, :, None] * g[:, None, :]
    out = torch.zeros((n_node, 3, 3), dtype=outer.dtype, device=outer.device)
    if observable == "flux":
        out.index_add_(0, edge_index[0].to(torch.int64), outer, alpha=-1.0)
        return out
    out.index_add_(0, edge_index[1].to(torch.int64), outer, alpha=0.5)
    out.index_add_(0, edge_index[0].to(torch.int64), outer, alpha=-0.5)
    return out


def field_force(born: torch.Tensor, efield: Any) -> torch.Tensor:
    """``F_i = Z_i^T E`` for ``born`` ``(nf, nloc, 3, 3)`` and a field in V/Å; eV/Å."""
    e = torch.as_tensor(efield, dtype=born.dtype, device=born.device).reshape(3)
    return torch.einsum("fiab,a->fib", born, e)
