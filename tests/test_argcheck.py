"""The `long_range` block: deepmd-lr's schema, validated and resolved."""

import math

import pytest

from mace_lr.argcheck import (
    ChargeNetSettings,
    LongRangeSettings,
    alpha_safety,
    default_alpha,
)
from mace_lr.lr import IsolatedLongRangeEnergy, LongRangeEnergy


def test_defaults_resolve_to_pme_with_auto_alpha():
    s = LongRangeSettings.from_dict({}, r_max=6.0)
    assert s.alpha == pytest.approx(0.4)
    assert s.reciprocal["method"] == "pme"
    assert s.charge_net.type == "copy_readouts" and s.charge_net.charge_scale == 0.1
    assert isinstance(s.build_term(), LongRangeEnergy)


def test_auto_alpha_rule():
    assert default_alpha(6.0) == 0.4
    assert default_alpha(5.0) == 0.48
    assert default_alpha(4.5) == 0.53
    assert default_alpha(4.0) == 0.6


def test_auto_alpha_needs_r_max():
    with pytest.raises(ValueError, match="needs r_max"):
        LongRangeSettings.from_dict({"reciprocal": {"alpha": "auto"}})


def test_alpha_safety_warns_and_refuses():
    assert alpha_safety(0.4, 6.0) == pytest.approx(math.erfc(2.4))
    with pytest.warns(UserWarning, match="erfc"):
        alpha_safety(0.35, 6.0)  # erfc(2.1) = 3.0e-3: warn band (1e-3, 1e-2]
    with pytest.raises(ValueError, match="cannot represent"):
        alpha_safety(0.3, 6.0)  # erfc(1.8) = 1.1e-2: refused
    with pytest.warns(UserWarning):
        assert alpha_safety(0.2, 6.0, allow_unsafe=True) > 1e-2
    with pytest.raises(ValueError):
        LongRangeSettings.from_dict({"reciprocal": {"alpha": 0.2}}, r_max=6.0)
    s = LongRangeSettings.from_dict(
        {"reciprocal": {"alpha": 0.2}, "allow_unsafe_alpha": True}, r_max=6.0
    )
    assert s.alpha == 0.2 and s.to_dict()["allow_unsafe_alpha"] is True


def test_deepmd_lr_block_is_accepted_verbatim():
    block = {
        "charge_net": {
            "type": "mlp",
            "neuron": [64, 64],
            "activation_function": "silu",
            "charge_scale": 0.1,
        },
        "reciprocal": {
            "alpha": 0.4,
            "method": "pme",
            "mesh_dimensions": [10, 10, 10],
            "spline_order": 6,
            "slab_correction": False,
        },
    }
    s = LongRangeSettings.from_dict(block, r_max=6.0)
    assert s.reciprocal["mesh_dimensions"] == [10, 10, 10]
    again = LongRangeSettings.from_dict(s.to_dict(), r_max=6.0)
    assert again.to_dict() == s.to_dict()


def test_reciprocal_errors_come_from_the_term():
    with pytest.raises(ValueError, match="only apply to method='pme'"):
        LongRangeSettings.from_dict(
            {"reciprocal": {"alpha": 0.4, "method": "ewald", "mesh_spacing": 1.0}}
        )
    with pytest.raises(ValueError, match="silently dropped"):
        LongRangeSettings.from_dict({"reciprocal": {"alpha": 0.4, "spline_order": 7}})
    s = LongRangeSettings.from_dict(
        {"reciprocal": {"alpha": 0.4, "method": "isolated"}}
    )
    assert isinstance(s.build_term(), IsolatedLongRangeEnergy)


def test_unknown_keys_are_refused():
    with pytest.raises(ValueError, match="unknown long_range keys"):
        LongRangeSettings.from_dict({"reciprocal": {"alpha": 0.4}, "rcut": 6.0})
    with pytest.raises(ValueError, match="unknown charge_net keys"):
        ChargeNetSettings.from_dict({"neurons": [64]})
    with pytest.raises(TypeError, match="unexpected long-range parameters"):
        LongRangeSettings.from_dict({"reciprocal": {"alpha": 0.4, "rcut": 6.0}})


def test_charge_scale_zero_is_refused():
    with pytest.raises(ValueError, match="never learn"):
        ChargeNetSettings.from_dict({"charge_scale": 0.0})
    with pytest.raises(ValueError, match="charge_net.type"):
        ChargeNetSettings.from_dict({"type": "linear"})


def test_heads_enabled_and_sr_shift():
    s = LongRangeSettings.from_dict(
        {
            "reciprocal": {"alpha": 0.4},
            "heads_enabled": {"pt_head": False, "Default": True},
            "sr_shift": "zero",
        }
    )
    assert s.head_enabled("pt_head") is False and s.head_enabled("Default") is True
    assert (
        LongRangeSettings.from_dict({"reciprocal": {"alpha": 0.4}}).head_enabled(
            "pt_head"
        )
        is False
    )
    assert (
        LongRangeSettings.from_dict({"reciprocal": {"alpha": 0.4}}).head_enabled(
            "anything"
        )
        is True
    )
    assert s.sr_shift == "zero" and s.to_dict()["sr_shift"] == "zero"
    with pytest.raises(ValueError, match="sr_shift"):
        LongRangeSettings.from_dict(
            {"reciprocal": {"alpha": 0.4}, "sr_shift": "median"}
        )
    with pytest.raises(ValueError, match="booleans"):
        LongRangeSettings.from_dict(
            {"reciprocal": {"alpha": 0.4}, "heads_enabled": {"pt_head": "no"}}
        )


def test_validate_heads_warns_on_unknown_heads_and_checks_mlp_width():
    s = LongRangeSettings.from_dict(
        {"reciprocal": {"alpha": 0.4}, "heads_enabled": {"pt_head": False}}
    )
    with pytest.warns(UserWarning, match="does not have"):
        s.validate_heads(["Default"])
    mlp = LongRangeSettings.from_dict(
        {
            "reciprocal": {"alpha": 0.4},
            "charge_net": {"type": "mlp", "neuron": [64, 64]},
        }
    )
    mlp.validate_heads(["Default"], energy_mlp_width=16)  # single head: no constraint
    with pytest.raises(ValueError, match="must equal the energy readout MLP width"):
        mlp.validate_heads(["pt_head", "Default"], energy_mlp_width=16)
    mlp.validate_heads(["pt_head", "Default"], energy_mlp_width=64)
