"""``MACELR``: ScaleShiftMACE plus latent charges and the nvalchemiops long-range term.

The short-range path is ``ScaleShiftMACE.forward`` verbatim (MACE is MIT
licensed; the copied block is marked). After the interaction layers a second
set of readouts (:class:`mace_lr.fitting.charge.ChargeReadouts`) produces one
latent charge per atom, scaled by the ``lr_q_prefactor`` buffer and projected
exactly onto each graph's total charge. The long-range term then receives

* ``data["positions"]`` -- the *strained* positions when a virial or stress is
  requested (``prepare_graph`` writes them back into ``data``), and
* the strained cell rebuilt by :func:`mace_lr.model.utils.displaced_cell`,

so ``get_outputs`` differentiates ``inter_e + e_lr`` with respect to the
position leaf and the displacement and returns forces, virials and stress that
include the electrostatics. (Upstream ``MACELES`` feeds ``GraphContext``'s
unstrained tensors and has an identically zero long-range virial.)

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

import torch
from e3nn.util.jit import compile_mode
from mace.modules.models import ScaleShiftMACE
from mace.modules.utils import get_outputs, prepare_graph
from mace.tools.scatter import scatter_sum

from mace_lr.argcheck import LongRangeSettings
from mace_lr.fitting.charge import (
    ChargeReadouts,
    check_charge_filter,
    energy_mlp_width,
    filter_charges,
    project_to_total_charge,
    projection_shift,
)
from mace_lr.model.utils import displaced_cell

#: Runtime-swappable reciprocal settings (the term holds no parameters).
RUNTIME_KEYS = (
    "method",
    "mesh_spacing",
    "mesh_dimensions",
    "spline_order",
    "k_cutoff",
    "accuracy",
    "slab_correction",
    "pbc",
    "isolated",
    "slab_open_axis_length",
    "max_isolated_atoms",
    "mesh_follow_cell",
)


def _buffer_mismatch(buffer: torch.Tensor, expected: float) -> bool:
    """Compare a 0-d buffer with its setting at the buffer's own precision (float32 checkpoints)."""
    value = float(buffer.item())
    tol = max(1e-12, 10.0 * torch.finfo(buffer.dtype).eps) * max(1.0, abs(expected))
    return abs(value - expected) > tol


def _check_lr_buffers(module: torch.nn.Module, incompatible_keys: Any) -> None:
    """``load_state_dict`` post-hook: a checkpoint must carry this model's alpha."""
    del incompatible_keys
    if not isinstance(module, MACELR):
        return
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
    """Head index the charge path sees: ``charge_head_map`` applied (absent on old pickles)."""
    index = getattr(module, "lr_charge_head_index", None)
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
        super().__init__(**kwargs)
        settings = LongRangeSettings.from_dict(
            lr_arguments or {}, r_max=float(self.r_max.item()), heads=list(self.heads)
        )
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
        self.register_load_state_dict_post_hook(_check_lr_buffers)

    # ------------------------------------------------------------------ config
    @property
    def lr_arguments(self) -> dict[str, Any]:
        """The resolved ``long_range`` block (what ``extract_config_mace_model`` stores)."""
        return self.lr_settings.to_dict()

    def set_long_range(self, **runtime: Any) -> None:
        """Swap runtime reciprocal settings (method, mesh, slab ...); refuse alpha/charge_scale.

        The term holds no parameters, so the choice of ``pme`` vs ``ewald``,
        the mesh, the slab correction or the open-axis length belongs to the
        simulation, not the checkpoint. ``alpha`` and ``charge_scale`` define
        what the network learned and are refused.
        """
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
        reciprocal = dict(self.lr_settings.reciprocal)
        if reciprocal.get("method") != runtime.get("method", reciprocal.get("method")):
            # switching method: drop the other method's knobs so the term does not refuse them
            for key in (
                "mesh_spacing",
                "mesh_dimensions",
                "mesh_follow_cell",
                "spline_order",
                "k_cutoff",
                "accuracy",
            ):
                reciprocal.pop(key, None)
        reciprocal.update({k: v for k, v in runtime.items() if k != "alpha"})
        new_settings = LongRangeSettings.from_dict(
            {**self.lr_settings.to_dict(), "reciprocal": reciprocal},
            r_max=float(self.r_max.item()),
            heads=list(self.heads),
        )
        self.long_range_energy = new_settings.build_term()
        self.lr_settings = new_settings

    def long_range_energy_for(
        self, cell: Any, pbc: Any, settings: dict[str, Any] | None = None
    ):
        """The MD engine's long-range term for one system (``mace_lr.lr.system``).

        ``alpha``, method and spline order are the model's; ``pbc`` picks the
        3D sum or a slab (Yeh-Berkowitz on the real cell); the cell sets the
        PME mesh, never coarser than ``1/(2 alpha)``. ``settings`` overrides
        the model's ``reciprocal`` block (alpha may not change).
        """
        from mace_lr.lr.system import (  # noqa: PLC0415
            SystemLongRangeEnergy,
            system_reciprocal,
        )

        block = dict(self.lr_settings.reciprocal)
        if settings:
            alpha = settings.get("alpha", block["alpha"])
            if abs(float(alpha) - float(block["alpha"])) > 1e-12:
                raise ValueError(
                    f"alpha is fixed at {block['alpha']} for this model; got {alpha}"
                )
            if settings.get("method", block.get("method")) != block.get("method"):
                for key in (
                    "mesh_spacing",
                    "mesh_dimensions",
                    "spline_order",
                    "k_cutoff",
                ):
                    block.pop(key, None)
            block.update(settings)
        return SystemLongRangeEnergy(**system_reciprocal(block, cell, pbc))

    @property
    def effective_charge_filter(self) -> tuple[float, float] | None:
        """The filter forward applies: the override if set, else the trained one."""
        override = getattr(self, "_charge_filter_override", None)
        if override is None:
            return getattr(self.lr_settings, "charge_filter", None)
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

    def extra_repr(self) -> str:
        return f"alpha={self.lr_settings.alpha}, charge_head={self.lr_settings.charge_net.type}"

    # ---------------------------------------------------------------- forward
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
        if lammps_mliap:
            raise RuntimeError(
                "MACELR needs every atom's position and the cell; the LAMMPS ML-IAP "
                "path passes neither (Ewald is a collective k-space sum)."
            )
        if compute_hessian:
            raise NotImplementedError(
                "compute_hessian is not supported by MACELR (vmap through the warp "
                "electrostatics kernels is unverified); use finite differences of the forces."
            )
        if compute_atomic_stresses:
            raise NotImplementedError(
                "compute_atomic_stresses is not supported by MACELR: the reciprocal-space "
                "energy has no pairwise (edge) decomposition."
            )

        # ---- ScaleShiftMACE.forward, verbatim (mace/modules/models.py) ---------
        ctx = prepare_graph(
            data,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_displacement=compute_displacement,
            lammps_mliap=lammps_mliap,
        )
        is_lammps = ctx.is_lammps
        num_atoms_arange = ctx.num_atoms_arange.to(torch.int64)
        num_graphs = ctx.num_graphs
        displacement = ctx.displacement
        positions = ctx.positions
        vectors = ctx.vectors
        lengths = ctx.lengths
        cell = ctx.cell
        node_heads = ctx.node_heads.to(torch.int64)
        interaction_kwargs = ctx.interaction_kwargs
        lammps_natoms = interaction_kwargs.lammps_natoms
        lammps_class = interaction_kwargs.lammps_class

        node_e0 = self.atomic_energies_fn(data["node_attrs"])[
            num_atoms_arange, node_heads
        ]
        e0 = scatter_sum(
            src=node_e0, index=data["batch"], dim=0, dim_size=num_graphs
        ).to(vectors.dtype)

        node_feats = self.node_embedding(data["node_attrs"])
        edge_attrs = self.spherical_harmonics(vectors)
        edge_feats, cutoff = self.radial_embedding(
            lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers
        )

        if hasattr(self, "pair_repulsion"):
            pair_node_energy = self.pair_repulsion_fn(
                lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers
            )
            if is_lammps:
                pair_node_energy = pair_node_energy[: lammps_natoms[0]]
        else:
            pair_node_energy = torch.zeros_like(node_e0)

        if hasattr(self, "joint_embedding"):
            embedding_features: dict[str, torch.Tensor] = {}
            for name, _ in self.embedding_specs.items():
                embedding_features[name] = data[name]
            node_feats += self.joint_embedding(data["batch"], embedding_features)
            if hasattr(self, "embedding_readout"):
                embedding_node_energy = torch.atleast_1d(
                    self.embedding_readout(node_feats, node_heads)[
                        num_atoms_arange, node_heads
                    ].squeeze(-1)
                )
                e0 += scatter_sum(
                    src=embedding_node_energy,
                    index=data["batch"],
                    dim=0,
                    dim_size=num_graphs,
                )

        node_es_list = [pair_node_energy]
        node_feats_list: list[torch.Tensor] = []
        for i, (interaction, product) in enumerate(
            zip(self.interactions, self.products, strict=True)
        ):
            node_attrs_slice = data["node_attrs"]
            if is_lammps and i > 0:
                node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]
            node_feats, sc = interaction(
                node_attrs=node_attrs_slice,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=data["edge_index"],
                cutoff=cutoff,
                first_layer=(i == 0),
                lammps_class=lammps_class,
                lammps_natoms=lammps_natoms,
            )
            if is_lammps and i == 0:
                node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]
            node_feats = product(
                node_feats=node_feats, sc=sc, node_attrs=node_attrs_slice
            )
            node_feats_list.append(node_feats)

        for i, readout in enumerate(self.readouts):
            feat_idx = -1 if len(self.readouts) == 1 else i
            node_es_list.append(
                readout(node_feats_list[feat_idx], node_heads)[
                    num_atoms_arange, node_heads
                ]
            )

        node_feats_out = torch.cat(node_feats_list, dim=-1)
        node_inter_es = torch.sum(torch.stack(node_es_list, dim=0), dim=0)
        node_inter_es = self.scale_shift(node_inter_es, node_heads)
        inter_e = scatter_sum(node_inter_es, data["batch"], dim=-1, dim_size=num_graphs)
        # ---- end of the verbatim block -----------------------------------------

        # Latent charges: bypass scale_shift and E0, exact total-charge projection.
        q_raw = (
            self.charge_readouts(
                node_feats_list,
                _charge_heads(self, node_heads),
                num_atoms_arange,
            )
            * self.lr_q_prefactor
        )
        total_charge = data.get("total_charge")
        if total_charge is None:
            total_charge = torch.zeros(
                num_graphs, dtype=q_raw.dtype, device=q_raw.device
            )
        total_charge = total_charge.reshape(-1)
        charges = project_to_total_charge(
            q_raw, data["batch"], total_charge, num_graphs
        )
        shift = projection_shift(q_raw, data["batch"], total_charge, num_graphs)
        if training and getattr(self, "_charge_filter_override", None) is not None:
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

        # Long-range term on the STRAINED positions and cell (see module docstring).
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
        node_lr_energy = self.long_range_energy(
            pos_lr,
            charges,
            cell_lr,
            data["batch"],
            pbc.reshape(num_graphs, 3),
            graph_mask=graph_mask,
            num_graphs=num_graphs,
        ).to(inter_e.dtype)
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
            training=training,
            compute_force=compute_force,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_hessian=False,
            compute_edge_forces=compute_edge_forces,
        )

        return {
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
            "node_feats": node_feats_out,
        }
