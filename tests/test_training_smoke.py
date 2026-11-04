"""The training CLI end to end (subprocess, real files, GPU).

Each run trains the 20-frame water example for a few epochs. Asserted: the
alias is exercised, the model is a MACELR, checkpoints and the pickled model
are written, the validation loss goes down from the initial evaluation, the
long-range metrics are logged, --restart_latest resumes, a changed alpha on
restart is refused, EMA/SWA pass the stage-two switch with a smooth mean|q|,
--enable_oeq / --only_cueq are refused, and two heads train with the term on one of them.
"""

from __future__ import annotations

import glob
import json
import subprocess

import ase.io
import pytest
import torch

from tests.paths import LR_YAML, PY, REPO, WATER20
from tests.training_cli import COMMON, eval_rows, run_train


def test_example_configs_are_complete_runs(monkeypatch):
    """Every example YAML parses as a whole run of the training CLI (no training)."""
    from mace.tools.arg_parser import build_default_arg_parser

    from mace_lr.register import extend_arg_parser, read_lr_arguments

    parser = extend_arg_parser(build_default_arg_parser())
    examples = {
        "01-bulk": ["train.yaml"],
        "02-sr-lr-ft": ["sr.yaml", "lr.yaml", "ft.yaml"],
    }
    for folder, names in examples.items():
        monkeypatch.chdir(REPO / "examples" / folder)  # lr_arguments: long_range.yaml
        for name in names:
            args = parser.parse_args(["--config", name])
            block = read_lr_arguments(args.lr_arguments)
            assert (block is not None) == (args.model == "MACELR"), name
            if block is not None:
                assert block["reciprocal"]["alpha"] == 0.4, name


@pytest.mark.gpu
def test_train_restart_and_alpha_refusal(tmp_path):
    work = tmp_path / "work"
    result = run_train(work, "--max_num_epochs", "2")
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    log = result.stdout + result.stderr
    assert "model requested MACELR" in log and "Building MACELR" in log
    assert glob.glob(str(work / "checkpoints" / "smoke_run-1_epoch-*.pt"))
    model_file = work / "smoke.model"
    assert model_file.exists()
    rows = eval_rows(work)
    initial = next(r for r in rows if r["epoch"] is None)
    final = max((r for r in rows if r["epoch"] is not None), key=lambda r: r["epoch"])
    assert final["loss"] < initial["loss"]
    assert {"lr_share_inter", "mean_abs_q", "max_abs_q"} <= set(final)
    # the pickled model loads with mace_lr and is a MACELR that evaluates a frame
    import mace_lr  # noqa: F401
    from mace_lr.model import MACELR

    # map_location does not move e3nn's compiled Wigner constants; MACECalculator
    # also calls .to(device) after loading -- so do we.
    model = torch.load(model_file, weights_only=False, map_location="cpu").to("cpu")
    assert isinstance(model, MACELR) and model.lr_settings.alpha == 0.4
    # a state-dict rebuild reproduces the pickled model's predictions
    from mace.tools.scripts_utils import extract_model

    from tests.model_utils import to_batch

    frame = ase.io.read(WATER20, index=0)
    from mace.tools import AtomicNumberTable

    zt = AtomicNumberTable([int(z) for z in model.atomic_numbers])
    data = to_batch([frame], r_max=float(model.r_max), z_table=zt)
    e_pickled = float(model(data, compute_force=False)["energy"])
    rebuilt = extract_model(model, map_location="cpu")
    assert abs(float(rebuilt(data, compute_force=False)["energy"]) - e_pickled) <= 1e-10

    # restart to a third epoch
    result = run_train(work, "--max_num_epochs", "3", "--restart_latest")
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "Loading checkpoint" in result.stdout + result.stderr
    assert any(r["epoch"] == 2 for r in eval_rows(work))
    # restart with a changed alpha is refused
    bad_yaml = tmp_path / "alpha05.yaml"
    bad_yaml.write_text(open(LR_YAML).read().replace("alpha: 0.4", "alpha: 0.5"))
    result = run_train(
        work, "--max_num_epochs", "4", "--restart_latest", lr_yaml=str(bad_yaml)
    )
    assert result.returncode != 0
    assert "lr_alpha" in result.stdout + result.stderr


@pytest.mark.gpu
def test_ema_swa_stage_two_and_smooth_charges(tmp_path):
    result = run_train(
        tmp_path / "work",
        "--max_num_epochs",
        "3",
        "--ema",
        "--swa",
        "--start_swa",
        "1",
        name="swa",
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "Changing loss based on Stage Two" in result.stdout + result.stderr
    rows = [r for r in eval_rows(tmp_path / "work") if r["epoch"] is not None]
    rows.sort(key=lambda r: r["epoch"])
    q = [r["mean_abs_q"] for r in rows]
    assert len(q) >= 3
    for a, b in zip(q, q[1:], strict=False):
        assert abs(b - a) <= 0.2 * a, q


@pytest.mark.gpu
def test_enable_oeq_and_only_cueq_are_refused(tmp_path):
    """--enable_cueq True trains (tests/test_cueq.py); these two are refused."""
    for flags in (
        ["--enable_oeq", "True"],
        ["--enable_cueq", "True", "--only_cueq", "True"],
    ):
        result = run_train(
            tmp_path / "work", "--max_num_epochs", "1", *flags, name="refused"
        )
        assert result.returncode != 0
        assert ("enable_oeq" in result.stdout + result.stderr) or (
            "only_cueq" in result.stdout + result.stderr
        )


@pytest.mark.gpu
def test_two_heads_with_the_term_on_one(tmp_path):
    frames = ase.io.read(WATER20, index=":")
    ase.io.write(tmp_path / "a.xyz", frames[:10])
    ase.io.write(tmp_path / "b.xyz", frames[10:])
    lr_yaml = tmp_path / "lr.yaml"
    lr_yaml.write_text(open(LR_YAML).read() + "heads_enabled: {no_lr: false}\n")
    heads = json.dumps(
        {
            "with_lr": {"train_file": str(tmp_path / "a.xyz")},
            "no_lr": {"train_file": str(tmp_path / "b.xyz")},
        }
    )
    result = run_train(
        tmp_path / "work",
        "--max_num_epochs",
        "1",
        "--heads",
        heads,
        name="heads",
        lr_yaml=str(lr_yaml),
        train_file=WATER20,
    )
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-4000:]
    import mace_lr  # noqa: F401

    model = torch.load(
        tmp_path / "work" / "heads.model", weights_only=False, map_location="cpu"
    )
    assert model.heads == ["with_lr", "no_lr"]
    assert model.lr_head_enabled.tolist() == [True, False]


@pytest.mark.gpu
@pytest.mark.slow
def test_train_float32(tmp_path):
    result = run_train(
        tmp_path / "work", "--max_num_epochs", "1", dtype="float32", name="f32"
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.slow
def test_train_on_cpu(tmp_path):
    result = run_train(
        tmp_path / "work",
        "--max_num_epochs",
        "1",
        device="cpu",
        name="cpu",
        timeout=3600,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.gpu
def test_one_layer_macelr_trains(tmp_path):
    """Roadmap A.1: a strictly local MACELR (one layer, ZBL, Agnesi) trains and round-trips."""
    work = tmp_path / "work"
    result = run_train(
        work,
        "--max_num_epochs",
        "1",
        "--num_interactions",
        "1",
        "--pair_repulsion",
        "--distance_transform",
        "Agnesi",
        name="one_layer",
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    from mace.tools.scripts_utils import extract_model

    import mace_lr  # noqa: F401
    from mace_lr.model import MACELR
    from tests.model_utils import to_batch

    model = torch.load(work / "one_layer.model", weights_only=False, map_location="cpu")
    model = model.to("cpu")
    assert isinstance(model, MACELR) and int(model.num_interactions.item()) == 1
    assert hasattr(model, "pair_repulsion_fn")
    assert (
        model.radial_embedding.distance_transform.__class__.__name__
        == "AgnesiTransform"
    )
    from mace.tools import AtomicNumberTable

    frame = ase.io.read(WATER20, index=0)
    zt = AtomicNumberTable([int(z) for z in model.atomic_numbers])
    data = to_batch([frame], r_max=float(model.r_max), z_table=zt)
    out = model(data, compute_force=True)
    rebuilt = extract_model(model, map_location="cpu")  # the vendored one-layer config
    again = rebuilt(data, compute_force=True)
    assert float((again["energy"] - out["energy"]).abs().max()) <= 1e-10
    assert float((again["charges"] - out["charges"]).abs().max()) <= 1e-10
    rows = eval_rows(work)
    assert rows and {"lr_share_inter", "mean_abs_q"} <= set(rows[-1])


@pytest.mark.gpu
def test_local_two_layer_macelr_trains_and_partitions(tmp_path):
    """Two layers with the local block: trains, round-trips, partitions over two devices."""
    work = tmp_path / "work"
    result = run_train(
        work, "--max_num_epochs", "1", "--num_interactions", "2", "--interaction",
        "LocalResidualInteractionBlock", "--pair_repulsion", "--distance_transform",
        "Agnesi", name="local",
    )  # fmt: skip
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    from mace.tools import AtomicNumberTable
    from mace.tools.scripts_utils import extract_model

    import mace_lr  # noqa: F401
    from mace_lr.model import MACELR, LocalResidualInteractionBlock, receptive_hops
    from mace_lr.nvalchemi import build_evaluator
    from tests.model_utils import to_batch

    model = torch.load(work / "local.model", weights_only=False, map_location="cpu")
    model = model.to("cpu")
    assert isinstance(model, MACELR) and int(model.num_interactions.item()) == 2
    assert isinstance(model.interactions[1], LocalResidualInteractionBlock)
    assert receptive_hops(model) == 1
    frame = ase.io.read(WATER20, index=0)
    zt = AtomicNumberTable([int(z) for z in model.atomic_numbers])
    data = to_batch([frame], r_max=float(model.r_max), z_table=zt)
    out = model(data, compute_force=True)
    rebuilt = extract_model(model, map_location="cpu")
    again = rebuilt(data, compute_force=True)
    assert float((again["energy"] - out["energy"]).abs().max()) <= 1e-10
    assert float((again["charges"] - out["charges"]).abs().max()) <= 1e-10
    one = build_evaluator(str(work / "local.model"), frame, memory_headroom=None)
    two = build_evaluator(
        str(work / "local.model"), frame, devices=["cuda", "cuda"], memory_headroom=None
    )
    e1, f1 = one(frame.get_positions())
    f1 = f1.clone()
    e2, f2 = two(frame.get_positions())
    assert e2 == pytest.approx(e1, abs=1e-9)
    torch.testing.assert_close(f2, f1, rtol=0, atol=1e-9)


@pytest.mark.gpu
def test_train_charge_head_only_keeps_the_short_range_weights(tmp_path):
    """The curriculum stage: from a trained MACELR, only the charge head changes."""
    work = tmp_path / "work"
    first = run_train(
        work, "--max_num_epochs", "1", "--num_interactions", "1", name="base"
    )
    assert first.returncode == 0, first.stdout[-4000:] + first.stderr[-4000:]
    stage = run_train(
        work, "--max_num_epochs", "2", "--num_interactions", "1", "--foundation_model",
        str(work / "base.model"), "--multiheads_finetuning", "False", "--E0s",
        "foundation", "--train_charge_head_only", name="head",
    )  # fmt: skip
    assert stage.returncode == 0, stage.stdout[-4000:] + stage.stderr[-4000:]
    assert (
        "--train_charge_head_only: training the charge head"
        in stage.stdout + stage.stderr
    )
    base = torch.load(
        work / "base.model", weights_only=False, map_location="cpu"
    ).state_dict()
    head = torch.load(
        work / "head.model", weights_only=False, map_location="cpu"
    ).state_dict()
    frozen = [k for k in head if k in base and not k.startswith("charge_readouts.")]
    # scale_shift.shift comes back per head ([1]) from the foundation path: compare values
    assert frozen and all(
        torch.equal(head[k].reshape(-1), base[k].reshape(-1)) for k in frozen
    )
    assert any(
        not torch.equal(head[k], base[k])
        for k in head
        if k.startswith("charge_readouts.")
    )
    refused = run_train(work, "--max_num_epochs", "1", "--num_interactions", "1",
                   "--train_charge_head_only", name="nofound")  # fmt: skip
    assert refused.returncode != 0 and "needs" in refused.stderr


@pytest.mark.gpu
def test_two_head_curriculum_keeps_both_heads(tmp_path):
    """SR with two heads, then the charge head only with ``--foundation_head all``:
    both heads' readouts, scale and shift survive, the charge head trains."""
    frames = ase.io.read(WATER20, index=":")
    ase.io.write(tmp_path / "a.xyz", frames[:10])
    ase.io.write(tmp_path / "b.xyz", frames[10:])
    heads = json.dumps(
        {
            "a": {"train_file": str(tmp_path / "a.xyz"), "E0s": "average"},
            "b": {"train_file": str(tmp_path / "b.xyz"), "E0s": "average"},
        }
    )
    work = tmp_path / "work"
    sr = subprocess.run(
        [PY, "-m", "mace_lr.cli.run_train", "--name", "sr2", "--model", "ScaleShiftMACE",
         "--train_file", WATER20, "--heads", heads, "--default_dtype", "float64",
         "--device", "cuda", "--work_dir", str(work), "--max_num_epochs", "1",
         "--num_interactions", "1", *COMMON],
        capture_output=True, text=True, timeout=1800, cwd=REPO,
    )  # fmt: skip
    assert sr.returncode == 0, sr.stdout[-4000:] + sr.stderr[-4000:]
    stage = run_train(
        work, "--max_num_epochs", "2", "--num_interactions", "1", "--heads", heads,
        "--foundation_model", str(work / "sr2.model"), "--foundation_head", "all",
        "--multiheads_finetuning", "False", "--E0s", "average",
        "--train_charge_head_only", "--charge_shift_weight", "10", name="lr2",
    )  # fmt: skip
    assert stage.returncode == 0, stage.stdout[-4000:] + stage.stderr[-4000:]
    log = stage.stdout + stage.stderr
    assert "foundation_head all: keeping the foundation's heads ['a', 'b']" in log
    assert "transferred the energy readouts, scale and shift of every head" in log
    import mace_lr  # noqa: F401

    base = torch.load(work / "sr2.model", weights_only=False, map_location="cpu")
    head = torch.load(work / "lr2.model", weights_only=False, map_location="cpu")
    assert base.heads == ["a", "b"] == head.heads
    ours, theirs = head.state_dict(), base.state_dict()
    kept = [k for k in theirs if k.startswith(("readouts.", "scale_shift."))]
    assert kept and all(torch.equal(ours[k], theirs[k]) for k in kept)
    rows = eval_rows(work)
    assert {"rmse_qn", "lr_share_inter"} <= set(
        max((r for r in rows if r.get("epoch") is not None), key=lambda r: r["epoch"])
    )
    other = json.dumps({"a": {"train_file": str(tmp_path / "a.xyz")},
                        "c": {"train_file": str(tmp_path / "b.xyz")}})  # fmt: skip
    refused = run_train(
        work, "--max_num_epochs", "1", "--num_interactions", "1", "--heads", other,
        "--foundation_model", str(work / "sr2.model"), "--foundation_head", "all",
        "--multiheads_finetuning", "False", "--train_charge_head_only", name="bad",
    )  # fmt: skip
    assert refused.returncode != 0 and "same heads in the same order" in refused.stderr


@pytest.mark.slow
def test_stock_model_delegates_to_mace_run_train(tmp_path):
    """Roadmap A.1(5): with --model ScaleShiftMACE the wrapper equals stock mace_run_train.

    One epoch on the CPU (deterministic), same seed: the saved models' state
    dicts and the logged metrics must agree to round-off.
    """
    common = [
        "--name",
        "delegate",
        "--model",
        "ScaleShiftMACE",
        "--train_file",
        WATER20,
        "--default_dtype",
        "float64",
        "--device",
        "cpu",
        "--max_num_epochs",
        "1",
        *COMMON,
    ]
    works = {}
    for tag, module in (
        ("ours", "mace_lr.cli.run_train"),
        ("stock", "mace.cli.run_train"),
    ):
        work = tmp_path / tag
        result = subprocess.run(
            [PY, "-m", module, "--work_dir", str(work), *common],
            capture_output=True,
            text=True,
            timeout=1800,
            cwd=REPO,
        )
        assert result.returncode == 0, (
            tag,
            result.stdout[-3000:] + result.stderr[-3000:],
        )
        works[tag] = work
    import mace_lr  # noqa: F401

    ours = torch.load(
        works["ours"] / "delegate.model", weights_only=False, map_location="cpu"
    )
    stock = torch.load(
        works["stock"] / "delegate.model", weights_only=False, map_location="cpu"
    )
    assert type(ours).__name__ == type(stock).__name__ == "ScaleShiftMACE"
    sd_a, sd_b = ours.state_dict(), stock.state_dict()
    assert set(sd_a) == set(sd_b)
    worst = max(
        float((sd_a[k].double() - sd_b[k].double()).abs().max())
        for k in sd_a
        if sd_a[k].numel() > 0  # e3nn keeps empty bias tensors
    )
    assert worst <= 1e-12, worst
    rows_a, rows_b = eval_rows(works["ours"]), eval_rows(works["stock"])
    assert len(rows_a) == len(rows_b) >= 2
    for a, b in zip(rows_a, rows_b, strict=True):
        for key in ("loss", "mae_e", "mae_f", "rmse_e", "rmse_f"):
            if key in a and key in b:
                assert abs(a[key] - b[key]) <= 1e-10 * max(1.0, abs(b[key])), key
