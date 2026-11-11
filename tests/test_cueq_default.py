"""The default of ``enable_cueq`` (``None``): cuEquivariance on a CUDA device
when it is installed, e3nn otherwise; a failed conversion under the default
falls back to e3nn with a warning, an explicit ``True`` raises
(``mace_lr.cueq.wanted``, ``as_requested``). Runs without cuEquivariance:
the converter is replaced by stubs.
"""

from __future__ import annotations

import logging

import pytest
import torch

from mace_lr import cueq


@pytest.mark.parametrize("installed", [True, False])
def test_the_default_follows_the_device(monkeypatch, installed):
    monkeypatch.setattr(cueq, "available", lambda: installed)
    assert cueq.wanted(None, "cuda") is installed
    assert cueq.wanted(None, torch.device("cuda", 0)) is installed
    assert cueq.wanted(None, "cpu") is False
    assert cueq.wanted(True, "cpu") is True
    assert cueq.wanted(False, "cuda") is False


def test_as_requested_converts_only_when_wanted(monkeypatch):
    model = torch.nn.Linear(2, 2)
    converted = torch.nn.Linear(2, 2)
    monkeypatch.setattr(cueq, "available", lambda: True)
    monkeypatch.setattr(cueq, "to_cueq", lambda m, device=None: converted)
    assert cueq.as_requested(model, None, "cuda") is converted
    assert cueq.as_requested(model, None, "cpu") is model
    assert cueq.as_requested(model, None) is model  # the model's own device: CPU
    assert cueq.as_requested(model, False, "cuda") is model
    assert cueq.as_requested(model, True, "cpu") is converted


def test_a_failed_conversion_falls_back_only_under_the_default(monkeypatch, caplog):
    model = torch.nn.Linear(2, 2)

    def refuse(m, device=None):
        raise NotImplementedError("not this model")

    monkeypatch.setattr(cueq, "available", lambda: True)
    monkeypatch.setattr(cueq, "to_cueq", refuse)
    with caplog.at_level(logging.WARNING):
        assert cueq.as_requested(model, None, "cuda") is model
    assert "not this model" in caplog.text and "running in e3nn" in caplog.text
    with pytest.raises(NotImplementedError, match="not this model"):
        cueq.as_requested(model, True, "cuda")
