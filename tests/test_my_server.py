"""Quick correctness checks for YOUR server: the first 25 requests of every public workload.

Fast enough to run after every change (`pytest -q`). Passing these does not mean you meet the
SLOs; it means you didn't break the tokens. Add your own tests below (an allocator test is a
good first one).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from harness.run import run  # noqa: E402
from serve import load_server  # noqa: E402

WORKLOADS = sorted((ROOT / "workloads").glob("w*.json"))


@pytest.mark.parametrize("path", WORKLOADS, ids=[p.stem for p in WORKLOADS])
def test_tokens_are_correct_on_a_slice(path):
    wl = json.loads(path.read_text())
    wl["requests"] = wl["requests"][:25]
    res = run(load_server("mine"), wl)
    assert res.status in ("PASS", "DNF"), res.message
