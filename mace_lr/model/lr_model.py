"""``MACELR``: ScaleShiftMACE plus latent charges and the nvalchemiops long-range term.

The short-range path is ``ScaleShiftMACE.forward`` verbatim (MACE is MIT
licensed; the copied block is marked). After the interaction layers a second
set of readouts (:class:`mace_lr.fitting.charge.ChargeReadouts`) produces one
latent charge per atom, scaled by the ``lr_q_prefactor`` buffer and projected
exactly onto each graph's total charge. The long-range term then receives

* ``data["positions"]`` -- the *strained* positions when a virial or stress is
  requested (``prepare_graph`` writes them back into ``data``), and
* the strained cell rebuilt by :func:`displaced_cell`,

so ``get_outputs`` differentiates ``inter_e + e_lr`` with respect to the
position leaf and the displacement and returns forces, virials and stress that
include the electrostatics.

``E_lr`` is added after ``scale_shift`` and outside ``E0``, in eV, and -- by
project decision -- folded into ``node_energy`` as well, so every per-atom
consumer sees the full energy. Buffers: ``lr_alpha`` and ``lr_q_prefactor``
(0-d, persistent: checkpoints hold only state dicts, and a post-load hook
refuses a mismatch with the model's settings, which is what makes ``alpha``
immutable across ``--restart_latest``); ``lr_head_enabled`` (non-persistent,
rebuilt from the settings and ``heads``). The long-range term itself has no
parameters or buffers, so ``method``/mesh/slab settings can be swapped at
runtime with :meth:`MACELR.set_long_range`.

State-dict naming rule (``tests/test_state_dict_keys.py``): MACE's
``remove_pt_head`` slices by substring, so no key this class adds may contain
``atomic_energies``, ``scale``, ``shift``, ``embedding_readout.linear`` or --
unless laid out per head like the energy readouts -- ``readouts``.
"""

from __future__ import annotations

from typing import Any

import ase.data
import torch
from e3nn.util.jit import compile_mode
from mace.modules.models import ScaleShiftMACE
from mace.modules.utils import get_outputs, prepare_graph
from mace.tools.scatter import scatter_sum

from mace_lr.argcheck import LongRangeSettings
from mace_lr.fitting.charge import (
    ChargeReadouts,
    charge_envelope,
    check_charge_filter,
    energy_mlp_width,
    filter_charges,
    projection_shift,
)
from mace_lr.fitting.multipole import MultipoleReadouts
from mace_lr.lr.induced import induced_charges, induced_dipoles
from mace_lr.lr.reference.ewald_torch import open_axis_normal
from mace_lr.lr.reference.multipole_torch import traceless
from mace_lr.lr.system import system_long_range_energy
from mace_lr.lr.term import (
    _BATCH_SETTINGS,
    _METHOD_SETTINGS,
    _SUM_SETTINGS,
    TERM_CLASSES,
)
from mace_lr.model.graph import (
    forward_graph,
    graph_e0,
    set_product_chunk,
    short_range_block,
)
from mace_lr.model.hessian import lr_hessians
from mace_lr.model.last_layer import keep_last_layer_irreps

#: The multipole prefactor buffers and the settings each one must match.
_MULTIPOLE_BUFFERS = (
    ("lr_u_prefactor", "dipole_net", "dipole_scale"),
    ("lr_kappa_prefactor", "induced_charge", "kappa_scale"),
    ("lr_alpha_prefactor", "induced_dipole", "alpha_scale"),
    ("lr_quad_prefactor", "quadrupole_net", "quadrupole_scale"),
)

#: Runtime-swappable reciprocal settings (the term holds no parameters):
#: every setting but ``alpha``.
RUNTIME_KEYS = (
    *(key for key in _SUM_SETTINGS if key != "alpha"),
    *_BATCH_SETTINGS,
    # The MD engine's isolated term only: the dtype its all-pairs kernel runs
    # in (default: the model's). Refused by the batched model's term.
    "isolated_dtype",
)


def displaced_cell(
    cell: torch.Tensor, displacement: torch.Tensor | None
) -> torch.Tensor:
    """The strained cell MACE uses for its edge shifts but does not return.

    ``prepare_graph`` applies ``cell + cell @ sym(D)`` (``sym(D) = ½(D + Dᵀ)``)
    inside ``get_symmetric_displacement`` and discards it; ``GraphContext.cell``
    is the unstrained one. Feeding that to a long-range term gives an
    identically zero long-range virial (upstream ``MACELES`` does exactly
    this). Rebuilding the strained cell here keeps ``−∂E/∂D`` complete.
    """
    cell3 = cell.reshape(-1, 3, 3)
    if displacement is None:
        return cell3
    sym = 0.5 * (displacement + displacement.transpose(-1, -2))
    return cell3 + torch.matmul(cell3, sym)


def _buffer_mismatch(buffer: torch.Tensor, expected: float) -> bool:
    """Compare a buffer with its setting at float32 precision.

    float32 precision whatever the buffer's dtype: a model built or trained in
    float32 and later cast to float64 carries the float32-rounded value
    (alpha 0.4 -> 0.40000000596), and a rebuild must accept it. A real change
    of alpha or charge_scale is many orders of magnitude larger.
    """
    value = float(buffer.item())
    tol = 10.0 * torch.finfo(torch.float32).eps * max(1.0, abs(expected))
    return abs(value - expected) > tol


def _check_lr_buffers(module: torch.nn.Module, incompatible_keys: Any) -> None:
    """``load_state_dict`` post-hook: a checkpoint must carry this model's alpha.

    Saved models reference the hook by this name: keep it.
    """
    del incompatible_keys
    if _buffer_mismatch(module.lr_alpha, module.lr_settings.alpha):
        raise ValueError(
            f"the loaded state dict carries lr_alpha={float(module.lr_alpha.item())} but this "
            f"model was built with alpha={module.lr_settings.alpha}. alpha defines the "
            "short-/long-range split the network was trained for and cannot change on "
            "restart; rebuild the model with the checkpoint's alpha or start a new training."
        )
    if _buffer_mismatch(
        module.lr_q_prefactor, module.lr_settings.charge_net.charge_scale
    ):
        raise ValueError(
            f"the loaded state dict carries lr_q_prefactor={float(module.lr_q_prefactor.item())} "
            f"but this model was built with charge_scale="
            f"{module.lr_settings.charge_net.charge_scale}; the charge head's weights are only "
            "meaningful with the scale they were trained at."
        )
    for buffer_name, block_name, key in _MULTIPOLE_BUFFERS:
        block = getattr(module.lr_settings, block_name, None)
        buffer = getattr(module, buffer_name, None)
        if block is not None and buffer is not None:
            if _buffer_mismatch(buffer, getattr(block, key)):
                raise ValueError(
                    f"the loaded state dict carries {buffer_name}="
                    f"{float(buffer.item())} but this model was built with "
                    f"{block_name}.{key}={getattr(block, key)}; the readout's weights "
                    "are only meaningful with the scale they were trained at."
                )
    envelope = module.lr_charge_envelope
    trained_envelope = module.lr_settings.charge_net.envelope
    if envelope is not None and trained_envelope is not None:
        if any(
            _buffer_mismatch(envelope[k], float(trained_envelope[k])) for k in range(2)
        ):
            raise ValueError(
                f"the loaded state dict carries lr_charge_envelope={envelope.tolist()} but this "
                f"model was built with envelope={list(trained_envelope)}; the charge head was "
                "trained through that envelope."
            )
    trained = module.lr_settings.charge_filter
    buffer = getattr(module, "lr_charge_filter", None)
    if trained is not None and buffer is not None:
        if any(_buffer_mismatch(buffer[k], float(trained[k])) for k in range(2)):
            raise ValueError(
                f"the loaded state dict carries lr_charge_filter={buffer.tolist()} but this "
                f"model was built with charge_filter={list(trained)}; a trained filter is "
                "part of the model and cannot change on restart."
            )


def _charge_heads(module: torch.nn.Module, node_heads: torch.Tensor) -> torch.Tensor:
    """Head index the charge path sees: ``charge_head_map`` applied (None on old pickles)."""
    index = module.lr_charge_head_index
    if index is None:
        return node_heads
    return index[node_heads]


@compile_mode("unsupported")
class MACELR(ScaleShiftMACE):
    """ScaleShiftMACE + latent charges + reciprocal-space electrostatics.

    Parameters
    ----------
    lr_arguments
        The deepmd-lr ``long_range`` block (``charge_net``, ``reciprocal``,
        ``heads_enabled``, ``sr_shift``, ``allow_unsafe_alpha``); see
        :class:`mace_lr.argcheck.LongRangeSettings`. ``alpha: auto`` resolves
        against this model's ``r_max``.
    **kwargs
        Exactly ``ScaleShiftMACE``'s keyword arguments, so
        ``MACELR(**extract_config_mace_model(model))`` rebuilds a model.
    """

    def __init__(
        self, lr_arguments: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        if (
            kwargs.get("use_last_readout_only", False)
            and int(kwargs.get("num_interactions", 2)) == 1
        ):
            raise ValueError(
                "use_last_readout_only=True with num_interactions=1 builds a MACE "
                "with no readouts at all (the only readout is the first layer's, "
                "which that flag drops); the charge head would have nothing to copy. "
                "Use num_interactions >= 2 or use_last_readout_only=False."
            )
        first = kwargs.get("interaction_cls_first")
        if first is not None and getattr(first, "strictly_local", False):
            raise ValueError(
                f"interaction_cls_first={first.__name__} is for layers 2 and up "
                "(interaction_cls): the first layer must be a MACE block, which builds "
                "the one-hop features the local blocks refine."
            )
        super().__init__(**kwargs)
        settings = LongRangeSettings.from_dict(
            lr_arguments or {}, r_max=float(self.r_max.item())
        )
        if settings.needs_vector_features:
            # Before anything copies the energy readouts: the last layer's
            # readout is rebuilt for the full irreps (docs/multipoles.md).
            keep_last_layer_irreps(self, kwargs)
        settings.validate_heads(
            list(self.heads),
            energy_mlp_width=energy_mlp_width(self.readouts, len(self.heads)),
        )
        self.lr_settings = settings
        dtype = torch.get_default_dtype()
        self.register_buffer("lr_alpha", torch.tensor(settings.alpha, dtype=dtype))
        self.register_buffer(
            "lr_q_prefactor",
            torch.tensor(settings.charge_net.charge_scale, dtype=dtype),
        )
        self.register_buffer(
            "lr_charge_head_index",
            torch.tensor(
                settings.charge_head_index(list(self.heads)), dtype=torch.long
            ),
            persistent=False,
        )
        self.register_buffer(
            "lr_head_enabled",
            torch.tensor(
                [settings.head_enabled(h) for h in self.heads], dtype=torch.bool
            ),
            persistent=False,
        )
        cueq_config = kwargs.get("cueq_config")
        if settings.charge_net.type == "copy_readouts":
            self.charge_readouts = ChargeReadouts.from_energy_readouts(
                self.readouts, cueq_config
            )
        else:
            self.charge_readouts = ChargeReadouts.mlp(
                self.readouts,
                list(self.heads),
                settings.charge_net.neuron,
                settings.charge_net.activation_function,
                cueq_config,
            )
        self.long_range_energy = settings.build_term()
        #: Latent dipoles, inverse hardness and polarizability (docs/multipoles.md),
        #: None unless configured. Named so that MACE's ``remove_pt_head``
        #: slices only its per-head ``*_readouts`` (the class docstring).
        self.multipoles: MultipoleReadouts | None = None
        if settings.multipoles:
            alpha = settings.induced_dipole
            self.multipoles = MultipoleReadouts(
                self.readouts,
                dipoles=settings.dipole_net is not None,
                kappa=settings.induced_charge is not None,
                polarizability=None if alpha is None else alpha.readout_spec(),
                cueq_config=cueq_config,
                quadrupoles=None
                if settings.quadrupole_net is None
                else {"parts": settings.quadrupole_net.parts},
            )
            for buffer_name, block_name, key in _MULTIPOLE_BUFFERS:
                block = getattr(settings, block_name)
                if block is not None:
                    self.register_buffer(
                        buffer_name, torch.tensor(getattr(block, key), dtype=dtype)
                    )
        #: Short-contact envelope on the charges (``charge_net.envelope``, on
        #: by default): buffers only when configured (``lr_charge_envelope``
        #: is None otherwise), so a model with an envelope and one without
        #: refuse to cross-load, and the post-load hook refuses a changed window.
        self.charge_envelope: list[float] | None = settings.charge_net.envelope
        if self.charge_envelope is not None:
            max_radius = max(
                ase.data.covalent_radii[z] for z in kwargs["atomic_numbers"]
            )
            envelope_cutoff = 2.0 * max_radius * self.charge_envelope[1]
            if envelope_cutoff > float(self.r_max):
                raise ValueError(
                    f"charge_net.envelope must reach 1 within r_max={float(self.r_max):g} A "
                    f"for every element pair; this window extends to {envelope_cutoff:g} A. "
                    "Lower x_hi or increase r_max to avoid a charge jump at the cutoff."
                )
            self.register_buffer(
                "lr_charge_envelope",
                torch.tensor(self.charge_envelope, dtype=dtype),
            )
            self.register_buffer(
                "lr_covalent_radii",
                torch.tensor(ase.data.covalent_radii, dtype=dtype),
            )
        else:
            self.lr_charge_envelope = None
        if settings.charge_filter is not None:
            # Registered only when configured: a checkpoint trained with a
            # filter and one without then refuse to cross-load (missing /
            # unexpected key), and the post-load hook refuses a changed pair.
            self.register_buffer(
                "lr_charge_filter", torch.tensor(settings.charge_filter, dtype=dtype)
            )
        #: Simulation-time override: None = the model's own filter, False = off,
        #: (c_t, delta) = that filter. Refused in training (see forward).
        self._charge_filter_override: Any = None
        #: Simulation-time: atoms per chunk of the product blocks, None = all
        #: at once (:meth:`set_product_chunk`).
        self._product_chunk: int | None = None
        self.register_load_state_dict_post_hook(_check_lr_buffers)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A model saved by an older version lacks what was added since and
        # runs as it was saved: no charge_head_map, no charge envelope (the
        # setting and the buffer), no simulation-time charge-filter override,
        # no product chunks.
        super().__setstate__(state)
        for name in (
            "lr_charge_head_index",
            "lr_charge_envelope",
            "charge_envelope",
            "_charge_filter_override",
            "multipoles",
            "_product_chunk",
        ):
            if not hasattr(self, name):
                setattr(self, name, None)

    # ------------------------------------------------------------------ config
    @property
    def lr_arguments(self) -> dict[str, Any]:
        """The resolved ``long_range`` block (what ``extract_config_mace_model`` stores)."""
        return self.lr_settings.to_dict()

    def _runtime_reciprocal(self, runtime: dict[str, Any]) -> dict[str, Any]:
        """Merge simulation settings for both the batched model and the MD engine."""
        if (
            "alpha" in runtime
            and abs(float(runtime["alpha"]) - self.lr_settings.alpha) > 1e-12
        ):
            raise ValueError(
                f"alpha is fixed at {self.lr_settings.alpha} for this model (the network "
                f"learned the erfc(alpha r)/r remainder); got {runtime['alpha']}"
            )
        if "charge_scale" in runtime:
            raise ValueError("charge_scale is fixed for a trained charge head")
        unknown = sorted(set(runtime) - set(RUNTIME_KEYS) - {"alpha"})
        if unknown:
            raise ValueError(
                f"unknown long-range runtime settings: {unknown}; allowed: {list(RUNTIME_KEYS)}"
            )
        method = runtime.get("method")
        if method is not None and method not in TERM_CLASSES:
            # The engine's cluster term takes no method, so without this an
            # unknown one would be dropped there without a word.
            raise ValueError(
                f"method must be one of {tuple(TERM_CLASSES)}, got {method!r}"
            )
        reciprocal = dict(self.lr_settings.reciprocal)
        if reciprocal.get("method") != runtime.get("method", reciprocal.get("method")):
            # switching method: drop the other method's knobs so the term does not refuse them
            for key in _METHOD_SETTINGS:
                reciprocal.pop(key, None)
        if "accuracy" in runtime and "k_cutoff" not in runtime:
            # Saved settings contain the resolved cutoff. A new accuracy
            # must derive it again, rather than leave that old cutoff active.
            reciprocal.pop("k_cutoff", None)
        reciprocal.update({k: v for k, v in runtime.items() if k != "alpha"})
        return reciprocal

    def set_long_range(self, **runtime: Any) -> None:
        """Swap runtime reciprocal settings (method, mesh, slab ...); refuse alpha/charge_scale.

        The term holds no parameters, so the choice of ``pme`` vs ``ewald``,
        the mesh, the slab correction or the open-axis length belongs to the
        simulation, not the checkpoint. ``alpha`` and ``charge_scale`` define
        what the network learned and are refused.
        """
        self.lr_settings, self.long_range_energy = self.long_range_settings_with(
            **runtime
        )

    def long_range_settings_with(self, **runtime: Any):
        """``(settings, term)`` with ``runtime`` reciprocal settings applied, the
        model left as it is (:meth:`set_long_range` installs them)."""
        reciprocal = self._runtime_reciprocal(runtime)
        new_settings = LongRangeSettings.from_dict(
            {**self.lr_settings.to_dict(), "reciprocal": reciprocal},
            r_max=float(self.r_max.item()),
            heads=list(self.heads),
        )
        return new_settings, new_settings.build_term()

    def forward_graph(
        self,
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
        vectors: torch.Tensor,
        head=0,
    ) -> dict[str, torch.Tensor]:
        """Per-node short-range energy and raw charges on an explicit edge list (MD engine).

        MACE's convention: ``vectors = x[edge_index[1]] - x[edge_index[0]] +
        shift``, no zero-length edges. Returns ``node_energy_sr`` (E0 +
        scaled interaction energy) and ``charges_raw`` (after
        ``charge_scale``, before the projection onto the total charge, which
        is per system and belongs to the caller), plus the pieces. A model
        with dipoles or induced terms adds its local readouts as
        :meth:`multipole_moments` gives them (``dipoles``, ``quadrupoles``,
        ``kappa``, ``atomic_polarizability``); Φ, E and the induced terms are global and
        belong to the caller too. Nothing is batched, reduced or
        differentiated here.
        """
        # mace_lr.model.graph's function; this method adds the raw charges.
        out = forward_graph(self, node_attrs, edge_index, vectors, head)
        n = node_attrs.shape[0]
        arange = torch.arange(n, device=node_attrs.device)
        out["charges_raw"] = self.raw_charges(
            out["node_feats_list"],
            out["node_heads"],
            arange,
            edges=(out["edge_lengths"], node_attrs, edge_index),
        )
        if self.multipoles is not None:
            out.update(
                self.multipole_moments(
                    out["node_feats_list"], out["node_heads"], arange
                )
            )
        return out

    def envelope_factors(
        self,
        lengths: torch.Tensor,
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor | None:
        """Per-atom short-contact factors (``charge_net.envelope``), None when off."""
        bounds = self.lr_charge_envelope
        if bounds is None:
            return None
        return charge_envelope(
            lengths,
            node_attrs,
            edge_index,
            self.atomic_numbers,
            self.lr_covalent_radii,
            bounds,
            node_attrs.shape[0],
        )

    def raw_charges(
        self,
        node_feats_list: list[torch.Tensor],
        node_heads: torch.Tensor,
        num_atoms_arange: torch.Tensor,
        edges: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Raw charges with ``charge_head_map`` selecting the readout head, times
        ``charge_scale``, times the short-contact envelope (``edges`` =
        ``(lengths, node_attrs, edge_index)``, required when one is configured);
        before the projection onto the total charge."""
        x = (
            self.charge_readouts(
                node_feats_list, _charge_heads(self, node_heads), num_atoms_arange
            )
            * self.lr_q_prefactor
        )
        if self.lr_charge_envelope is not None:
            if edges is None:
                raise ValueError(
                    "this model has a charge envelope: raw_charges needs edges"
                )
            x = x * self.envelope_factors(*edges)
        return x

    def long_range_energy_for(
        self, cell: Any, pbc: Any, settings: dict[str, Any] | None = None
    ):
        """The MD engine's long-range term for one system (``mace_lr.lr.system``).

        ``alpha``, method and spline order are the model's; ``pbc`` picks the
        3D sum, a slab (Yeh-Berkowitz on the real cell) or, with no periodic
        axis, the direct isolated sum (in the model's dtype unless
        ``settings["isolated_dtype"]`` says otherwise); the cell sets the PME
        mesh, never coarser than ``1/(2 alpha)``. ``settings`` overrides the
        model's ``reciprocal`` block (alpha may not change).
        """
        if self.lr_settings.multipoles:
            from mace_lr.lr.system import SystemMultipoleEnergy

            return SystemMultipoleEnergy.for_model(self, cell, pbc, settings)
        block = self._runtime_reciprocal(settings or {})
        return system_long_range_energy(
            block, cell, pbc, default_kernel_dtype=next(self.parameters()).dtype
        )

    @property
    def effective_charge_filter(self) -> tuple[float, float] | None:
        """The filter forward applies: the override if set, else the trained one."""
        override = self._charge_filter_override
        if override is None:
            return self.lr_settings.charge_filter
        return check_charge_filter(override)

    def set_charge_filter(self, charge_filter: Any) -> None:
        """Simulation-time charge filter: None (the model's own), False (off) or ``(c_t, delta)``.

        Refused in training: training with an override would train one model
        and record another; a filter meant for training goes in
        ``long_range.charge_filter``.
        """
        if charge_filter is not None and charge_filter is not False:
            charge_filter = check_charge_filter(charge_filter)
        self._charge_filter_override = charge_filter

    def set_product_chunk(self, atoms: int | None) -> None:
        """Run the product blocks over ``atoms`` atoms at a time (None: all at once).

        The same results to round-off, at a lower peak memory: in a model
        with dipoles or an anisotropic α, the temporaries of the last layer's
        l > 0 symmetric contraction set the peak (docs/multipoles.md).
        """
        set_product_chunk(self, atoms)

    def extra_repr(self) -> str:
        text = f"alpha={self.lr_settings.alpha}, charge_head={self.lr_settings.charge_net.type}"
        envelope = self.lr_charge_envelope
        if envelope is not None:
            text += f", charge_envelope={[round(float(v), 3) for v in envelope]} r_cov"
        return text

    # ---------------------------------------------------------------- forward
    @staticmethod
    def _refuse(
        data: dict[str, torch.Tensor],
        compute_virials: bool,
        compute_stress: bool,
        compute_displacement: bool,
        compute_hessian: bool,
        compute_atomic_stresses: bool,
        lammps_mliap: bool,
    ) -> None:
        """Refuse the outputs MACELR cannot compute, before anything runs."""
        if lammps_mliap:
            raise RuntimeError(
                "MACELR needs every atom's position and the cell; the LAMMPS ML-IAP "
                "path passes neither (Ewald is a collective k-space sum)."
            )
        if compute_hessian and (
            compute_virials
            or compute_stress
            or compute_displacement
            or data["cell"].requires_grad
        ):
            raise NotImplementedError(
                "compute_hessian with compute_virials / compute_stress / "
                "compute_displacement is not supported by MACELR: the Hessian is taken "
                "at a fixed cell (nvalchemiops' position derivative of dE/dq is inexact "
                "when the cell requires grad). Ask for the Hessian in a separate call."
            )
        if compute_atomic_stresses:
            raise NotImplementedError(
                "compute_atomic_stresses is not supported by MACELR: the reciprocal-space "
                "energy has no pairwise (edge) decomposition."
            )

    def _charges(
        self,
        data: dict[str, torch.Tensor],
        node_feats_list: list[torch.Tensor],
        node_heads: torch.Tensor,
        num_atoms_arange: torch.Tensor,
        lengths: torch.Tensor,
        num_graphs: int,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Latent charges: ``(charges, raw, projected, projection shift)``.

        They bypass ``scale_shift`` and E0; the projection onto each graph's
        total charge is exact, and ``charges`` are the projected ones after
        the charge filter, when one applies.
        """
        q_raw = self.raw_charges(
            node_feats_list,
            node_heads,
            num_atoms_arange,
            edges=(lengths, data["node_attrs"], data["edge_index"]),
        )
        total_charge = data.get("total_charge")
        if total_charge is None:
            total_charge = torch.zeros(
                num_graphs, dtype=q_raw.dtype, device=q_raw.device
            )
        total_charge = total_charge.reshape(-1)
        shift = projection_shift(q_raw, data["batch"], total_charge, num_graphs)
        charges = q_raw + shift[data["batch"]]
        if training and self._charge_filter_override is not None:
            raise RuntimeError(
                "a simulation-time charge filter override is set (set_charge_filter); "
                "clear it with set_charge_filter(None) before training. A filter meant "
                "for training belongs in the config: long_range.charge_filter."
            )
        charges_projected = charges
        charge_filter = self.effective_charge_filter
        if charge_filter is not None:
            charges = filter_charges(
                charges, data["batch"], total_charge, num_graphs, charge_filter
            )
        return charges, q_raw, charges_projected, shift

    def _long_range(
        self,
        data: dict[str, torch.Tensor],
        charges: torch.Tensor,
        cell: torch.Tensor,
        displacement: torch.Tensor | None,
        num_graphs: int,
    ) -> torch.Tensor:
        """Per-atom long-range energy on the STRAINED positions and cell (module docstring)."""
        pos_lr = data["positions"]
        cell_lr = displaced_cell(cell, displacement)
        pbc = data.get("pbc")
        if pbc is None:
            pbc = torch.ones((num_graphs, 3), dtype=torch.bool, device=pos_lr.device)
        head_index = (
            data["head"]
            if "head" in data
            else torch.zeros(num_graphs, dtype=torch.long, device=pos_lr.device)
        )
        graph_mask = self.lr_head_enabled[head_index.to(torch.long)]
        return self.long_range_energy(
            pos_lr,
            charges,
            cell_lr,
            data["batch"],
            pbc.reshape(num_graphs, 3),
            graph_mask=graph_mask,
            num_graphs=num_graphs,
        )

    def multipole_moments(
        self,
        node_feats_list: list[torch.Tensor],
        node_heads: torch.Tensor,
        num_atoms_arange: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """``dipoles`` (N, 3) e·A, ``quadrupoles`` (N, 3, 3) e·A² (traceless),
        ``kappa`` (N,) e/V and ``atomic_polarizability`` (N,) or (N, 3, 3)
        e·A²/V, as configured: the readouts times their prefactors, then the
        positivity maps and the quadrupoles' trace removal."""
        settings = self.lr_settings
        raw = self.multipoles(
            node_feats_list, _charge_heads(self, node_heads), num_atoms_arange
        )
        out: dict[str, torch.Tensor] = {}
        if "dipoles" in raw:
            out["dipoles"] = raw["dipoles"] * self.lr_u_prefactor
        if "quadrupoles" in raw:
            out["quadrupoles"] = traceless(raw["quadrupoles"] * self.lr_quad_prefactor)
        if "kappa" in raw:
            kappa = raw["kappa"] * self.lr_kappa_prefactor
            out["kappa"] = kappa * kappa if settings.induced_charge.positive else kappa
        if "polarizability" in raw:
            alpha = raw["polarizability"] * self.lr_alpha_prefactor
            if settings.induced_dipole.positive:
                alpha = (
                    alpha * alpha
                    if alpha.ndim == 1
                    else alpha @ alpha.transpose(-1, -2)
                )
            out["atomic_polarizability"] = alpha
        return out

    def _long_range_multipoles(
        self,
        data: dict[str, torch.Tensor],
        charges: torch.Tensor,
        moments: dict[str, torch.Tensor],
        cell: torch.Tensor,
        displacement: torch.Tensor | None,
        num_graphs: int,
    ) -> dict[str, torch.Tensor]:
        """The long-range energy of ``q``, ``u`` and ``Q`` plus the induced
        energies, per atom, on the strained positions and cell, with Φ, E,
        ∇E (with quadrupoles), Δq and Δu."""
        pos_lr = data["positions"]
        pbc = data.get("pbc")
        if pbc is None:
            pbc = torch.ones((num_graphs, 3), dtype=torch.bool, device=pos_lr.device)
        head_index = (
            data["head"]
            if "head" in data
            else torch.zeros(num_graphs, dtype=torch.long, device=pos_lr.device)
        )
        cell_lr = displaced_cell(cell, displacement)
        terms = self.long_range_energy.multipoles(
            pos_lr,
            charges,
            moments.get("dipoles"),
            cell_lr,
            data["batch"],
            pbc.reshape(num_graphs, 3),
            graph_mask=self.lr_head_enabled[head_index.to(torch.long)],
            num_graphs=num_graphs,
            quadrupoles=moments.get("quadrupoles"),
        )
        out = {
            "node_energy": terms.energy,
            "potential": terms.potential,
            "field": terms.field,
        }
        if terms.field_gradient is not None:
            out["field_gradient"] = terms.field_gradient
        if "kappa" in moments:
            dq, u_iq = induced_charges(
                terms.potential,
                moments["kappa"],
                data["batch"],
                num_graphs,
                neutral=self.lr_settings.induced_charge.neutral,
            )
            out["induced_charges"] = dq
            out["node_energy"] = out["node_energy"] + u_iq
        if "atomic_polarizability" in moments:
            du, u_iu = induced_dipoles(terms.field, moments["atomic_polarizability"])
            out["induced_dipoles"] = du
            out["node_energy"] = out["node_energy"] + u_iu
        out["polarization"] = self._polarization(
            data,
            pos_lr,
            cell_lr,
            charges,
            moments,
            out,
            pbc.reshape(num_graphs, 3),
            num_graphs,
        )
        return out

    def _polarization(
        self,
        data: dict[str, torch.Tensor],
        positions: torch.Tensor,
        cell: torch.Tensor,
        charges: torch.Tensor,
        moments: dict[str, torch.Tensor],
        out: dict[str, torch.Tensor],
        pbc: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        """``(G, 3)`` e·A, Eq. 26: ``Σ (u + Δu)`` for every graph, plus the
        charges' moment ``Σ (q + Δq) r`` along every open axis: all of it for
        a graph without a periodic axis, and ``n̂ Σ (q + Δq) (r·n̂)`` for a
        slab, with the slab unwrapped along its normal ``n̂`` as the slab term
        unwraps it. Along a periodic axis the charge part is the Berry phase
        of :func:`born_charges_multipole`, not reported here."""
        batch = data["batch"]
        moment = torch.zeros_like(positions)
        for value in (moments.get("dipoles"), out.get("induced_dipoles")):
            if value is not None:
                moment = moment + value
        total_q = charges
        if out.get("induced_charges") is not None:
            total_q = total_q + out["induced_charges"]
        isolated = ~pbc.any(dim=1)
        charge_part = (total_q * isolated[batch].to(total_q.dtype))[:, None] * positions
        slab = pbc.sum(dim=1) == 2
        if bool(slab.any()):
            unwrapped, cell_s = self.long_range_energy.unwrap_slabs(
                positions, cell, pbc, batch
            )
            zero = torch.zeros_like(cell_s[0, 0])
            normals = torch.stack(
                [
                    open_axis_normal(cell_s[g], int((~pbc[g]).to(torch.long).argmax()))
                    if bool(slab[g])
                    else zero
                    for g in range(num_graphs)
                ]
            )
            n_atom = normals[batch]
            z = (unwrapped * n_atom).sum(-1)
            charge_part = charge_part + (total_q * z)[:, None] * n_atom
        return torch.zeros(
            num_graphs, 3, dtype=positions.dtype, device=positions.device
        ).index_add(0, batch, moment + charge_part)

    def forward(
        self,
        data: dict[str, torch.Tensor],
        training: bool = False,
        compute_force: bool = True,
        compute_virials: bool = False,
        compute_stress: bool = False,
        compute_displacement: bool = False,
        compute_hessian: bool = False,
        compute_edge_forces: bool = False,
        compute_atomic_stresses: bool = False,
        lammps_mliap: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        self._refuse(
            data,
            compute_virials,
            compute_stress,
            compute_displacement,
            compute_hessian,
            compute_atomic_stresses,
            lammps_mliap,
        )

        # ---- ScaleShiftMACE.forward (mace/modules/models.py), via short_range_block --
        ctx = prepare_graph(
            data,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_displacement=compute_displacement,
            lammps_mliap=lammps_mliap,
        )
        num_atoms_arange = ctx.num_atoms_arange.to(torch.int64)
        num_graphs = ctx.num_graphs
        displacement = ctx.displacement
        positions = ctx.positions
        vectors = ctx.vectors
        lengths = ctx.lengths
        cell = ctx.cell
        node_heads = ctx.node_heads.to(torch.int64)

        embedding_inputs = None
        if hasattr(self, "joint_embedding"):
            embedding_inputs = {name: data[name] for name in self.embedding_specs}
        block = short_range_block(
            self,
            data["node_attrs"],
            data["edge_index"],
            vectors,
            lengths,
            node_heads,
            num_atoms_arange,
            batch=data["batch"],
            embedding_inputs=embedding_inputs,
        )
        node_e0 = block["node_e0"]
        node_inter_es = block["node_inter_es"]
        node_feats_list = block["node_feats_list"]
        node_feats_out = torch.cat(node_feats_list, dim=-1)
        e0 = graph_e0(block, data["batch"], num_graphs, vectors.dtype)
        inter_e = scatter_sum(node_inter_es, data["batch"], dim=-1, dim_size=num_graphs)
        # ---- end of the ScaleShiftMACE part --------------------------------------

        charges, q_raw, charges_projected, shift = self._charges(
            data,
            node_feats_list,
            node_heads,
            num_atoms_arange,
            lengths,
            num_graphs,
            training,
        )
        multipole_out: dict[str, torch.Tensor] = {}
        if self.multipoles is None:
            node_lr_energy = self._long_range(
                data, charges, cell, displacement, num_graphs
            ).to(inter_e.dtype)
        else:
            moments = self.multipole_moments(
                node_feats_list, node_heads, num_atoms_arange
            )
            multipole_out = self._long_range_multipoles(
                data, charges, moments, cell, displacement, num_graphs
            )
            node_lr_energy = multipole_out.pop("node_energy").to(inter_e.dtype)
            multipole_out.update(moments)
        lr_energy = scatter_sum(
            node_lr_energy, data["batch"], dim=0, dim_size=num_graphs
        )

        total_energy = e0 + inter_e + lr_energy
        node_energy = (
            node_e0.clone().double()
            + node_inter_es.clone().double()
            + node_lr_energy.double()
        )

        forces, virials, stress, hessian, edge_forces = get_outputs(
            energy=inter_e + lr_energy,
            positions=positions,
            displacement=displacement,
            vectors=vectors,
            cell=cell,
            training=training or compute_hessian,
            compute_force=compute_force,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_hessian=False,
            compute_edge_forces=compute_edge_forces,
        )
        # The Hessian, short-range and long-range parts separately: MACE's vmap
        # over rows for the network, one backward per row through the charge
        # head and the electrostatics kernels (mace_lr.model.hessian).
        hessian_sr = hessian_lr = None
        if compute_hessian:
            hessian_sr, hessian_lr = lr_hessians(inter_e, lr_energy, positions)
            hessian = hessian_sr + hessian_lr

        return {
            **multipole_out,
            "energy": total_energy,
            "node_energy": node_energy,
            "interaction_energy": inter_e,
            "energy_short_range": e0 + inter_e,
            "energy_long_range": lr_energy,
            "lr_energy": lr_energy,
            "node_lr_energy": node_lr_energy,
            "charges": charges,
            "charges_raw": q_raw,
            "charges_projected": charges_projected,
            "charge_projection_shift": shift,
            "forces": forces,
            "edge_forces": edge_forces,
            "virials": virials,
            "stress": stress,
            "atomic_virials": None,
            "atomic_stresses": None,
            "displacement": displacement,
            "hessian": hessian,
            "hessian_short_range": hessian_sr,
            "hessian_long_range": hessian_lr,
            "node_feats": node_feats_out,
        }
