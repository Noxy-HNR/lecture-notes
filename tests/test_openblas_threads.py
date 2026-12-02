"""numpy's OpenBLAS reserves ~30 MB per CPU thread when it loads (0.6 GB on this 20-thread
laptop), and nothing in the app does BLAS-heavy math. Every program the app starts must cap it
before anything can import numpy."""
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"


@pytest.mark.parametrize("entry", ["main", "dashboard", "lessons", "repair", "streaming_worker"])
def test_entry_point_caps_openblas_before_any_import(entry):
    text = (SRC / f"{entry}.py").read_text(encoding="utf-8")
    cap = text.index('os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")')
    first_other_import = re.search(r"^(?:import (?!os\b)|from )", text, re.M).start()
    assert cap < first_other_import
