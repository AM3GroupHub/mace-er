"""Validated settings for the ``long_range`` block.

The block is deepmd-lr's, pasteable between the two projects::

    charge_net:  {type: copy_readouts, charge_scale: 0.1}
    reciprocal:  {alpha: 0.4, method: pme, mesh_dimensions: [10, 10, 10], spline_order: 6}
    heads_enabled: {pt_head: false}     # optional
    sr_shift: mean                      # optional: mean | zero
    allow_unsafe_alpha: false           # optional
    charge_filter: [0.0035, 0.0015]     # optional: (c_t, delta), exact zeros below c_t - delta
    charge_head_map: {mace: dft}        # optional: head -> head whose charge head it uses
    dipole_net: {dipole_scale: 0.1}     # optional: latent dipoles (docs/multipoles.md)
    induced_charge: {kappa_scale: 0.01, neutral: true, positive: true}
    induced_dipole: {alpha_scale: 0.01, anisotropic: true, alpha_irreps: 0e+1o+2e,
                     alpha_1o_weights_positive: false, positive: false}
    quadrupole_net: {quadrupole_scale: 0.1, quadrupole_irreps: auto}  # optional: latent quadrupoles

``reciprocal`` is validated by building the term once (cross-method keys,
spline order, slab/pbc pairing ... are refused there, in one place).
``alpha: auto`` resolves to ``round(2.4 / r_max, 2)`` (erfc(2.4) = 6.9e-4)
and every alpha is checked against ``r_max`` when one is known. Validation
that needs the model (the mlp head width in multi-head mode, the head names
in ``heads_enabled``) happens in :meth:`LongRangeSettings.validate_heads`.
"""

from __future__ import annotations

import copy
import math
import warnings
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

from mace_lr.fitting.charge import (
    CHARGE_HEAD_TYPES,
    DEFAULT_CHARGE_ENVELOPE,
    check_charge_filter,
)
from mace_lr.lr.term import (
    MIN_QUADRUPOLE_SPLINE_ORDER,
    build_long_range_energy,
    default_mesh_spacing,
)

#: erfc(alpha * r_max) above this is a warning: the network is handed a tail.
ALPHA_WARN_ERFC = 1e-3
#: ... and above this an error unless ``allow_unsafe_alpha`` is set.
ALPHA_REFUSE_ERFC = 1e-2
#: ``alpha: auto`` gives erfc(alpha * r_max) = erfc(2.4) = 6.9e-4.
AUTO_ALPHA_PRODUCT = 2.4

CHARGE_NET_TYPES = CHARGE_HEAD_TYPES
#: Reciprocal methods the dipole and induced terms support (docs/multipoles.md).
MULTIPOLE_METHODS = ("pme", "reference")
SR_SHIFT_MODES = ("mean", "zero")
_TOP_LEVEL_KEYS = (
    "charge_net",
    "reciprocal",
    "heads_enabled",
    "sr_shift",
    "allow_unsafe_alpha",
    "charge_filter",
    "charge_head_map",
    "dipole_net",
    "induced_charge",
    "induced_dipole",
    "quadrupole_net",
)
#: The optional multipole blocks of ``long_range``, in config order.
MULTIPOLE_BLOCKS = ("dipole_net", "induced_charge", "induced_dipole", "quadrupole_net")
#: The parts a quadrupole is read from (docs/multipoles.md).
QUADRUPOLE_PARTS = ("1o", "2e")


def default_alpha(r_max: float) -> float:
    """``round(2.4 / r_max, 2)``: r_max 6 -> 0.40, 5 -> 0.48, 4.5 -> 0.53, 4 -> 0.60."""
    if not r_max or r_max <= 0:
        raise ValueError(f"r_max must be positive to derive alpha, got {r_max}")
    return round(AUTO_ALPHA_PRODUCT / float(r_max), 2)


def alpha_safety(alpha: float, r_max: float, allow_unsafe: bool = False) -> float:
    """Return erfc(alpha * r_max); warn above 1e-3, raise above 1e-2 unless allowed.

    The short-range network can only represent the screened pair tail
    ``erfc(alpha r)/r`` inside its cutoff; whatever is left beyond ``r_max``
    it cannot learn. Uses MACE's per-layer ``r_max``, not
    ``num_interactions * r_max``: a tail between atoms 1-2 cutoffs apart is
    representable only through intermediate atoms, which need not exist.
    """
    tail = math.erfc(float(alpha) * float(r_max))
    if tail > ALPHA_REFUSE_ERFC and not allow_unsafe:
        raise ValueError(
            f"alpha={alpha} leaves erfc(alpha * r_max) = {tail:.1e} at r_max={r_max} A, "
            "which the short-range network cannot represent. Use alpha >= "
            f"{AUTO_ALPHA_PRODUCT / r_max:.2f} (alpha: auto), or set "
            "allow_unsafe_alpha: true if you know what you are doing."
        )
    if tail > ALPHA_WARN_ERFC:
        warnings.warn(
            f"alpha={alpha} leaves erfc(alpha * r_max) = {tail:.1e} at r_max={r_max} A "
            f"(> {ALPHA_WARN_ERFC:.0e}); consider alpha >= {AUTO_ALPHA_PRODUCT / r_max:.2f}.",
            stacklevel=2,
        )
    return tail


class _DefaultsOnUnpickle:
    """Unpickling gives fields added since the object was saved their defaults.

    ``torch.save`` pickles a model whole, settings included, so a model saved
    by an older mace-lr lacks the newer fields, and one with a
    ``default_factory`` (``charge_head_map``) has no class attribute to fall
    back on.
    """

    def __setstate__(self, state: dict[str, Any]) -> None:
        for f in fields(self):
            if f.name in state:
                continue
            if f.default is not MISSING:
                state[f.name] = f.default
            elif f.default_factory is not MISSING:
                state[f.name] = f.default_factory()
        self.__dict__.update(state)


@dataclass
class ChargeNetSettings(_DefaultsOnUnpickle):
    """The head predicting per-atom latent charges from the shared node features."""

    type: str = "copy_readouts"
    #: Multiplies the raw head output. 0.1 from scratch, 0.01 when grafting onto
    #: pretrained weights; never 0 (at q = 0, dE/dq = 0 and the head is frozen).
    charge_scale: float = 0.1
    #: ``type: mlp`` only -- hidden widths of the charge MLP (deepmd-lr: [64, 64]).
    neuron: list[int] = field(default_factory=lambda: [64, 64])
    #: ``type: mlp`` only.
    activation_function: str = "silu"
    #: ``[x_lo, x_hi]``: switch an atom's charge off when a neighbour comes
    #: closer than ``x_lo`` covalent-radius sums, untouched beyond ``x_hi``
    #: (``mace_lr.fitting.charge.charge_envelope``). Bonded pairs sit near
    #: ``x = 1``; keep ``x_hi`` below the shortest fitted contact. ``null``
    #: switches it off.
    envelope: list[float] | None = field(
        default_factory=lambda: list(DEFAULT_CHARGE_ENVELOPE)
    )

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A model saved before the envelope existed has none: keep it that way
        # (its buffers are absent too), rather than claiming the default.
        state.setdefault("envelope", None)
        super().__setstate__(state)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ChargeNetSettings:
        data = dict(data or {})
        unknown = sorted(set(data) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown charge_net keys: {unknown}")
        settings = cls(**data)
        if settings.type not in CHARGE_NET_TYPES:
            raise ValueError(
                f"charge_net.type must be one of {CHARGE_NET_TYPES}, got {settings.type!r}"
            )
        if settings.envelope is not None:
            try:
                lo, hi = (float(v) for v in settings.envelope)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"charge_net.envelope must be [x_lo, x_hi], got {settings.envelope!r}"
                ) from exc
            if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo < hi):
                raise ValueError(
                    f"charge_net.envelope needs 0 <= x_lo < x_hi (covalent-radius sums), got {settings.envelope}"
                )
            settings.envelope = [lo, hi]
        scale = float(settings.charge_scale)
        if not math.isfinite(scale) or scale == 0.0:
            raise ValueError(
                f"charge_net.charge_scale must be a finite non-zero number, got {settings.charge_scale}: "
                "at charge_scale 0 every charge is 0, dE/dq vanishes and the head can never learn."
            )
        settings.charge_scale = scale
        settings.neuron = [int(n) for n in settings.neuron]
        if any(n < 1 for n in settings.neuron) or not settings.neuron:
            raise ValueError(
                f"charge_net.neuron must be a non-empty list of positive ints, got {settings.neuron}"
            )
        return settings

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"type": self.type, "charge_scale": self.charge_scale}
        if self.type == "mlp":
            data["neuron"] = list(self.neuron)
            data["activation_function"] = self.activation_function
        data["envelope"] = None if self.envelope is None else list(self.envelope)
        return data


def _finite_nonzero(name: str, value: Any) -> float:
    value = float(value)
    if not math.isfinite(value) or value == 0.0:
        raise ValueError(
            f"{name} must be a finite non-zero number, got {value}: at 0 the readout "
            "is multiplied by zero and can never learn"
        )
    return value


def _from_block(cls, name: str, data: Any):
    """``None``/absent -> None (off); a mapping (``{}`` for the defaults) -> settings."""
    if data is None or data is False:
        return None
    if data is True:
        data = {}
    if not isinstance(data, dict):
        raise TypeError(f"{name} must be a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - {f.name for f in fields(cls)})
    if unknown:
        raise ValueError(f"unknown {name} keys: {unknown}")
    return cls(**data)


@dataclass
class DipoleNetSettings(_DefaultsOnUnpickle):
    """Latent dipoles ``u_i`` (Cheng's ``use_dipole``), docs/multipoles.md."""

    #: Multiplies the summed ``1o`` readouts (Cheng's ``output_scale``).
    dipole_scale: float = 0.1

    @classmethod
    def from_dict(cls, data: Any) -> DipoleNetSettings | None:
        settings = _from_block(cls, "dipole_net", data)
        if settings is not None:
            settings.dipole_scale = _finite_nonzero(
                "dipole_net.dipole_scale", settings.dipole_scale
            )
        return settings

    def to_dict(self) -> dict[str, Any]:
        return {"dipole_scale": self.dipole_scale}


@dataclass
class QuadrupoleNetSettings(_DefaultsOnUnpickle):
    """Latent traceless quadrupoles ``Q_i`` (Cheng's ``use_quad``), docs/multipoles.md.

    MACELES's readout (``extensions.py:181-197, 462-467`` at ``0e868db``):
    per layer the weighted outer products of the ``1o`` channels (the linear
    block, the user's choice of 2026-11-24) plus, when the features hold
    ``2e``, a ``1x2e`` linear readout; summed, times ``quadrupole_scale``,
    then made traceless.
    """

    #: Multiplies the summed parts (Cheng's ``output_scale``, shared with q and u).
    quadrupole_scale: float = 0.1
    #: ``auto``: every part the features allow (MACELES's rule); or a
    #: '+'-joined subset of ``1o`` and ``2e``, refused when the features lack one.
    quadrupole_irreps: str = "auto"

    @property
    def parts(self) -> list[str] | None:
        """The fixed parts, or None for ``auto``."""
        if self.quadrupole_irreps == "auto":
            return None
        return [p.strip() for p in self.quadrupole_irreps.split("+") if p.strip()]

    @classmethod
    def from_dict(cls, data: Any) -> QuadrupoleNetSettings | None:
        settings = _from_block(cls, "quadrupole_net", data)
        if settings is None:
            return None
        settings.quadrupole_scale = _finite_nonzero(
            "quadrupole_net.quadrupole_scale", settings.quadrupole_scale
        )
        irreps = str(settings.quadrupole_irreps).strip()
        if irreps != "auto":
            parts = [p.strip() for p in irreps.split("+") if p.strip()]
            bad = sorted(set(parts) - set(QUADRUPOLE_PARTS))
            if bad or not parts or len(set(parts)) != len(parts):
                raise ValueError(
                    "quadrupole_net.quadrupole_irreps must be 'auto' or a '+'-joined "
                    f"subset of 1o, 2e, got {settings.quadrupole_irreps!r}"
                )
            irreps = "+".join(p for p in QUADRUPOLE_PARTS if p in parts)
        settings.quadrupole_irreps = irreps
        return settings

    def to_dict(self) -> dict[str, Any]:
        return {
            "quadrupole_scale": self.quadrupole_scale,
            "quadrupole_irreps": self.quadrupole_irreps,
        }


@dataclass
class InducedChargeSettings(_DefaultsOnUnpickle):
    """Induced charges ``Δq = −κ (Φ − μ_g)`` (docs/multipoles.md)."""

    #: Multiplies the summed ``κ`` readouts before ``positive`` (``kappa_scale``).
    kappa_scale: float = 0.01
    #: The constrained, neutral form; ``false`` is Cheng's ``Δq = −κΦ``.
    neutral: bool = True
    #: ``κ = κ̃²`` (Cheng's ``make_kappa_positive``); the neutral form needs it.
    positive: bool = True

    @classmethod
    def from_dict(cls, data: Any) -> InducedChargeSettings | None:
        settings = _from_block(cls, "induced_charge", data)
        if settings is None:
            return None
        settings.kappa_scale = _finite_nonzero(
            "induced_charge.kappa_scale", settings.kappa_scale
        )
        settings.neutral = bool(settings.neutral)
        settings.positive = bool(settings.positive)
        if settings.neutral and not settings.positive:
            raise ValueError(
                "induced_charge.neutral: true needs positive: true. The neutral form "
                "divides by the sum of kappa over each graph, which a signed kappa "
                "can bring to zero (docs/multipoles.md)."
            )
        return settings

    def to_dict(self) -> dict[str, Any]:
        return {
            "kappa_scale": self.kappa_scale,
            "neutral": self.neutral,
            "positive": self.positive,
        }


@dataclass
class InducedDipoleSettings(_DefaultsOnUnpickle):
    """Induced dipoles ``Δu = α E`` with a learned polarizability (docs/multipoles.md)."""

    #: Multiplies the summed ``α`` parts before ``positive`` (``alpha_scale``).
    alpha_scale: float = 0.01
    #: A symmetric 3x3 ``α`` from ``alpha_irreps``; ``false``: a scalar.
    anisotropic: bool = True
    #: The parts of an anisotropic ``α``: ``0e`` (scalar times identity),
    #: ``1o`` (outer products of vector channels), ``2e`` (needs max_L >= 2).
    alpha_irreps: str = "0e+1o+2e"
    #: Square the weights of the ``1o`` part (Cheng's ``alpha_1o_linear_w_pos``;
    #: his water runs used ``false``).
    alpha_1o_weights_positive: bool = False
    #: ``α → α²`` or ``A Aᵀ`` (Cheng's ``make_alpha_positive``).
    positive: bool = False

    @property
    def parts(self) -> list[str]:
        return [p.strip() for p in self.alpha_irreps.split("+") if p.strip()]

    @classmethod
    def from_dict(cls, data: Any) -> InducedDipoleSettings | None:
        settings = _from_block(cls, "induced_dipole", data)
        if settings is None:
            return None
        settings.alpha_scale = _finite_nonzero(
            "induced_dipole.alpha_scale", settings.alpha_scale
        )
        settings.anisotropic = bool(settings.anisotropic)
        settings.alpha_1o_weights_positive = bool(settings.alpha_1o_weights_positive)
        settings.positive = bool(settings.positive)
        parts = settings.parts
        bad = sorted(set(parts) - {"0e", "1o", "2e"})
        if bad or not parts or len(set(parts)) != len(parts):
            raise ValueError(
                "induced_dipole.alpha_irreps must be a '+'-joined subset of 0e, 1o, 2e, "
                f"got {settings.alpha_irreps!r}"
            )
        settings.alpha_irreps = "+".join(p for p in ("0e", "1o", "2e") if p in parts)
        return settings

    @property
    def needs_vectors(self) -> bool:
        """Whether this ``α`` reads l > 0 node features."""
        return self.anisotropic and any(p in self.parts for p in ("1o", "2e"))

    def readout_spec(self) -> dict[str, Any]:
        """What :class:`mace_lr.fitting.multipole.MultipoleReadouts` builds."""
        return {
            "anisotropic": self.anisotropic,
            "alpha_irreps": self.parts,
            "alpha_1o_weights_positive": self.alpha_1o_weights_positive,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha_scale": self.alpha_scale,
            "anisotropic": self.anisotropic,
            "alpha_irreps": self.alpha_irreps,
            "alpha_1o_weights_positive": self.alpha_1o_weights_positive,
            "positive": self.positive,
        }


@dataclass
class LongRangeSettings(_DefaultsOnUnpickle):
    """The whole ``long_range`` block, validated and resolved."""

    charge_net: ChargeNetSettings
    #: Resolved reciprocal settings, exactly what :func:`build_long_range_energy` takes.
    reciprocal: dict[str, Any]
    heads_enabled: dict[str, bool] = field(default_factory=dict)
    sr_shift: str = "mean"
    allow_unsafe_alpha: bool = False
    #: ``(c_t, delta)`` of the trained charge filter (deepmd-lr
    #: ``long_range.charge_filter``), or None. Part of the model: applied in
    #: training and in every simulation unless overridden at runtime.
    charge_filter: tuple[float, float] | None = None
    #: ``{head: owner}``: ``head`` computes its charges with ``owner``'s charge
    #: head (deepmd-lr ``charge_same_as``): one charge model shared by two
    #: label sources. Entries naming heads the model lacks are dropped.
    charge_head_map: dict[str, str] = field(default_factory=dict)
    #: Latent dipoles, induced charges, induced dipoles (docs/multipoles.md); each
    #: None (off, the default) or its settings.
    dipole_net: DipoleNetSettings | None = None
    induced_charge: InducedChargeSettings | None = None
    induced_dipole: InducedDipoleSettings | None = None
    #: Latent quadrupoles; None (off, the default) or its settings.
    quadrupole_net: QuadrupoleNetSettings | None = None

    @property
    def alpha(self) -> float:
        return float(self.reciprocal["alpha"])

    @property
    def multipoles(self) -> bool:
        """Whether any of dipoles, quadrupoles, induced charges or induced dipoles is on."""
        return any(getattr(self, name) is not None for name in MULTIPOLE_BLOCKS)

    @property
    def needs_vector_features(self) -> bool:
        """Whether a readout reads l > 0 features, so the last layer must keep them."""
        return (
            self.dipole_net is not None
            or self.quadrupole_net is not None
            or (self.induced_dipole is not None and self.induced_dipole.needs_vectors)
        )

    @classmethod
    def from_dict(
        cls,
        block: dict[str, Any] | None,
        r_max: float | None = None,
        heads: list[str] | None = None,
    ) -> LongRangeSettings:
        block = copy.deepcopy(block or {})
        if not isinstance(block, dict):
            raise TypeError(
                f"long_range block must be a mapping, got {type(block).__name__}"
            )
        unknown = sorted(set(block) - set(_TOP_LEVEL_KEYS))
        if unknown:
            raise ValueError(
                f"unknown long_range keys: {unknown}; allowed: {list(_TOP_LEVEL_KEYS)}"
            )

        charge_net = ChargeNetSettings.from_dict(block.get("charge_net"))

        reciprocal = dict(block.get("reciprocal") or {})
        alpha = reciprocal.get("alpha", "auto")
        if isinstance(alpha, str):
            if alpha != "auto":
                raise ValueError(
                    f"reciprocal.alpha must be a number or 'auto', got {alpha!r}"
                )
            if r_max is None:
                raise ValueError("reciprocal.alpha: auto needs r_max to resolve")
            alpha = default_alpha(r_max)
        reciprocal["alpha"] = float(alpha)
        dipole_net = DipoleNetSettings.from_dict(block.get("dipole_net"))
        induced_charge = InducedChargeSettings.from_dict(block.get("induced_charge"))
        induced_dipole = InducedDipoleSettings.from_dict(block.get("induced_dipole"))
        quadrupole_net = QuadrupoleNetSettings.from_dict(block.get("quadrupole_net"))
        dims = reciprocal.get("mesh_dimensions")
        if (
            any(
                s is not None
                for s in (dipole_net, induced_charge, induced_dipole, quadrupole_net)
            )
            and reciprocal.get("method", "pme") == "pme"
            and reciprocal.get("mesh_spacing") is None
            and (dims is None or any(m is None for m in dims))
        ):
            # Dipoles and induced terms need a finer mesh (term.MULTIPOLE_MESH_RULE),
            # quadrupoles a finer one still (term.QUADRUPOLE_MESH_RULE); a model
            # saved with its spacing keeps it.
            reciprocal["mesh_spacing"] = default_mesh_spacing(
                reciprocal["alpha"],
                multipoles=True,
                quadrupoles=quadrupole_net is not None,
            )
        # Build once: every cross-method / slab / spline refusal lives in the term.
        term = build_long_range_energy(reciprocal)
        resolved = term.serialize()

        allow_unsafe = bool(block.get("allow_unsafe_alpha", False))
        if r_max is not None:
            alpha_safety(resolved["alpha"], r_max, allow_unsafe=allow_unsafe)

        sr_shift = block.get("sr_shift", "mean")
        if sr_shift not in SR_SHIFT_MODES:
            raise ValueError(
                f"sr_shift must be one of {SR_SHIFT_MODES}, got {sr_shift!r}"
            )

        heads_enabled = dict(block.get("heads_enabled") or {})
        for name, flag in heads_enabled.items():
            if not isinstance(name, str) or not isinstance(flag, bool):
                raise ValueError("heads_enabled must map head names (str) to booleans")
        charge_head_map = dict(block.get("charge_head_map") or {})
        for name, owner in charge_head_map.items():
            if not isinstance(name, str) or not isinstance(owner, str):
                raise ValueError(
                    "charge_head_map must map head names (str) to head names (str)"
                )
        chained = sorted(
            o
            for n, o in charge_head_map.items()
            if o in charge_head_map and charge_head_map[o] != o and o != n
        )
        if chained:
            raise ValueError(
                f"charge_head_map: owners {chained} are themselves mapped to another head; "
                "map every head directly to the head that owns the charge model"
            )
        charge_head_map = {n: o for n, o in charge_head_map.items() if n != o}
        settings = cls(
            charge_net=charge_net,
            reciprocal=resolved,
            heads_enabled=heads_enabled,
            sr_shift=sr_shift,
            allow_unsafe_alpha=allow_unsafe,
            charge_filter=check_charge_filter(block.get("charge_filter")),
            charge_head_map=charge_head_map,
            dipole_net=dipole_net,
            induced_charge=induced_charge,
            induced_dipole=induced_dipole,
            quadrupole_net=quadrupole_net,
        )
        if settings.multipoles:
            settings.check_multipole_sum()
        if heads is not None:
            settings.validate_heads(heads)
        return settings

    def validate_heads(
        self, heads: list[str], energy_mlp_width: int | None = None
    ) -> None:
        """Model-dependent checks.

        Unknown head names in ``heads_enabled`` are tolerated with a warning (a
        removed ``pt_head`` is the common case). In multi-head mode an ``mlp``
        charge head's last width must equal the energy readout's MLP width,
        because MACE's ``remove_pt_head`` reshapes every ``readouts``-named
        weight with that width.
        """
        stale = {
            n: o
            for n, o in self.charge_head_map.items()
            if n not in heads or o not in heads
        }
        if stale:
            warnings.warn(
                f"charge_head_map entries name heads this model does not have: {stale} "
                f"(model heads: {list(heads)}); dropped.",
                stacklevel=2,
            )
            self.charge_head_map = {
                n: o for n, o in self.charge_head_map.items() if n not in stale
            }
        unknown = sorted(set(self.heads_enabled) - set(heads))
        if unknown:
            warnings.warn(
                f"heads_enabled names heads that this model does not have: {unknown} "
                f"(model heads: {list(heads)}); ignored.",
                stacklevel=2,
            )
        if (
            self.charge_net.type == "mlp"
            and len(heads) > 1
            and energy_mlp_width is not None
            and self.charge_net.neuron[-1] != energy_mlp_width
        ):
            raise ValueError(
                f"charge_net.neuron[-1]={self.charge_net.neuron[-1]} must equal the energy "
                f"readout MLP width {energy_mlp_width} in multi-head mode (MACE's "
                "remove_pt_head slices every readouts.* weight with that width)."
            )

    def head_enabled(self, name: str) -> bool:
        """Whether the long-range term is on for head ``name`` (default: on, except ``pt_head``)."""
        if name in self.heads_enabled:
            return self.heads_enabled[name]
        return name != "pt_head"

    def build_term(self):
        return build_long_range_energy(dict(self.reciprocal))

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "charge_net": self.charge_net.to_dict(),
            "reciprocal": copy.deepcopy(self.reciprocal),
        }
        if self.heads_enabled:
            data["heads_enabled"] = dict(self.heads_enabled)
        if self.sr_shift != "mean":
            data["sr_shift"] = self.sr_shift
        if self.allow_unsafe_alpha:
            data["allow_unsafe_alpha"] = True
        if self.charge_filter is not None:
            data["charge_filter"] = list(self.charge_filter)
        if self.charge_head_map:
            data["charge_head_map"] = dict(self.charge_head_map)
        for name in MULTIPOLE_BLOCKS:
            block = getattr(self, name)
            if block is not None:
                data[name] = block.to_dict()
        return data

    def check_multipole_sum(self) -> None:
        """Refuse the reciprocal settings the multipole terms cannot run on yet."""
        method = self.reciprocal.get("method", "pme")
        if method not in MULTIPOLE_METHODS:
            raise ValueError(
                f"dipoles and induced terms run on method {MULTIPOLE_METHODS}, got "
                f"{method!r}: nvalchemiops' multipole Ewald is written for Gaussian "
                "multipoles and refuses point ones (sigma = 0), and the explicit torch "
                "k-sum is method: reference (docs/multipoles.md)"
            )
        if self.reciprocal.get("isolated_kernel") == "chunked":
            raise ValueError(
                "the chunked isolated kernel takes charges only; dipoles and induced "
                "terms use the dense one (isolated_kernel: auto or dense)"
            )
        if (
            self.quadrupole_net is not None
            and method == "pme"
            and int(self.reciprocal.get("spline_order", 6))
            < MIN_QUADRUPOLE_SPLINE_ORDER
        ):
            raise ValueError(
                f"quadrupoles need reciprocal.spline_order >= {MIN_QUADRUPOLE_SPLINE_ORDER} "
                "(their forces use the third B-spline derivative), got "
                f"{self.reciprocal.get('spline_order')}"
            )

    def charge_head_index(self, heads: list[str]) -> list[int]:
        """Per head, the index of the head whose charge head it uses."""
        return [heads.index(self.charge_head_map.get(h, h)) for h in heads]
