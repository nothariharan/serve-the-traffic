"""Harness self-tests. They also show the engine's rules in action: read them."""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from harness.api import Seq, ServerError  # noqa: E402
from harness.engine import Engine  # noqa: E402
from harness.run import get_model  # noqa: E402


class FakeRecorder:
    def __init__(self):
        self.out = {}

    def check_active(self, rid, emit):
        pass

    def emit(self, rid, tok, now):
        self.out.setdefault(rid, []).append(tok)
        return False

    def step(self, now, cost, seqs):
        pass


def engine(blocks=32):
    return Engine(get_model(), num_blocks=blocks, host_blocks=8, max_seqs=8, max_tokens_per_step=512,
                  recorder=FakeRecorder())


PROMPT = [1, 403, 407, 261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426, 290, 300]


def generate(eng, rid, table, n, chunk=None):
    """Prefill (optionally in chunks), then decode n tokens with a KV cache."""
    out, pos = [], 0
    chunk = chunk or len(PROMPT)
    while pos < len(PROMPT):
        eng._steps_this_turn = 0
        piece = PROMPT[pos:pos + chunk]
        r = eng.step([Seq(rid, piece, pos, table, emit=pos + len(piece) == len(PROMPT))])
        pos += len(piece)
    out.append(r.emitted[rid].token)
    for _ in range(n - 1):
        eng._steps_this_turn = 0
        r = eng.step([Seq(rid, [out[-1]], len(PROMPT) + len(out) - 1, table)])
        out.append(r.emitted[rid].token)
    return out


def test_cache_matches_recompute():
    a = generate(engine(), "a", [0, 1, 2], 12)
    eng, seq, b = engine(), list(PROMPT), []
    for _ in range(12):
        eng._steps_this_turn = 0
        tok = eng.step([Seq("b", seq, 0, [5, 6, 7])]).emitted["b"].token
        b.append(tok)
        seq.append(tok)
    assert a == b


def test_chunked_prefill_matches_whole_prefill():
    assert generate(engine(), "a", [0, 1, 2], 8) == generate(engine(), "a", [3, 9, 4], 8, chunk=5)


def test_block_table_order_matters_not_block_ids():
    assert generate(engine(), "a", [0, 1, 2], 8) == generate(engine(), "a", [31, 7, 19], 8)


def test_overwritten_block_gives_wrong_tokens():
    eng = engine()
    good = generate(engine(), "a", [0, 1, 2], 6)
    out = generate(eng, "a", [0, 1, 2], 1)
    eng._steps_this_turn = 0
    eng.step([Seq("intruder", [1, 50, 60, 70], 0, [0])])    # someone reuses block 0
    for _ in range(5):
        eng._steps_this_turn = 0
        out.append(eng.step([Seq("a", [out[-1]], len(PROMPT) + len(out) - 1, [0, 1, 2])]).emitted["a"].token)
    assert out != good


def test_unwritten_slot_is_an_error():
    eng = engine()
    with pytest.raises(ServerError, match="never written"):
        eng.step([Seq("a", [5], 20, [0, 1])])               # positions 0..19 were never computed


def test_two_writers_same_slot_is_an_error():
    eng = engine()
    with pytest.raises(ServerError, match="both write"):
        eng.step([Seq("a", PROMPT[:4], 0, [3]), Seq("b", PROMPT[:4], 0, [3])])


def test_short_block_table_is_an_error():
    with pytest.raises(ServerError, match="block_table"):
        engine().step([Seq("a", PROMPT, 0, [0])])          # 18 tokens need 2 blocks


def test_swap_round_trip():
    eng = engine()
    good = generate(engine(), "a", [0, 1, 2], 6)
    out = generate(eng, "a", [0, 1, 2], 1)
    h = eng.swap_out([0, 1])
    eng._steps_this_turn = 0
    eng.step([Seq("x", PROMPT[:16] * 2, 0, [0, 1])])        # trash the GPU copies
    eng.swap_in(h, [10, 11])
    for _ in range(5):
        eng._steps_this_turn = 0
        out.append(eng.step([Seq("a", [out[-1]], len(PROMPT) + len(out) - 1, [10, 11, 2])]).emitted["a"].token)
    assert out == good


def test_clock_decode_is_memory_bound_prefill_is_compute_bound():
    from harness import clock
    assert clock.step_cost([(500, 1)]).bound == "memory"
    assert clock.step_cost([(0, 2048)]).bound == "compute"
    assert np.isclose(clock.KV_BYTES_PER_TOKEN, 114_688)
