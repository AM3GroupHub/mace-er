"""Paths the tests share: the checkout, the 20-frame water example and the interpreter."""

from __future__ import annotations

import sys
from pathlib import Path

#: The checkout (scripts/, examples/); the working directory of subprocesses.
REPO = Path(__file__).resolve().parents[1]
#: 20 frames of 192-atom water (12.43 A cell; examples/01-bulk) and the long-range
#: block the training tests pass with --lr_arguments.
WATER20 = str(REPO / "examples" / "01-bulk" / "water_20frames.xyz")
LR_YAML = str(Path(__file__).resolve().parent / "long_range.yaml")
#: The interpreter running the tests, for subprocesses.
PY = sys.executable
