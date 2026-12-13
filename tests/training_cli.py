"""The training CLI as the tests run it: a subprocess on the 20-frame water example."""

from __future__ import annotations

import glob
import json
import os
import subprocess

from tests.paths import LR_YAML, PY, REPO, WATER20

COMMON = [
    "--E0s",
    "average",
    "--r_max",
    "6.0",
    "--num_interactions",
    "2",
    "--num_channels",
    "32",
    "--max_L",
    "1",
    "--correlation",
    "3",
    "--batch_size",
    "4",
    "--loss",
    "stress",
    "--seed",
    "1",
    "--valid_fraction",
    "0.2",
]


def run_train(
    work_dir,
    *extra,
    name="smoke",
    device="cuda",
    dtype="float64",
    train_file=WATER20,
    lr_yaml=LR_YAML,
    timeout=1800,
):
    """``mace_er.cli.run_train`` with a MACEER on ``train_file``; ``extra`` CLI arguments go last."""
    cmd = [
        PY,
        "-m",
        "mace_er.cli.run_train",
        "--name",
        name,
        "--model",
        "MACEER",
        "--lr_arguments",
        lr_yaml,
        "--train_file",
        train_file,
        "--default_dtype",
        dtype,
        "--device",
        device,
        "--work_dir",
        str(work_dir),
        *COMMON,
        *extra,
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO
    )
    return result


def eval_rows(work_dir):
    """The evaluation rows of the run's ``results/*_train.txt`` logs."""
    rows = [
        json.loads(line)
        for path in glob.glob(os.path.join(work_dir, "results", "*_train.txt"))
        for line in open(path)
    ]
    return [r for r in rows if r.get("mode") == "eval"]
