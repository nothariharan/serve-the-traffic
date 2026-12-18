"""The engine: the GPU your server drives. Do not edit; read it.

It owns three things your server cannot fake:
  * the KV pool: a fixed number of physical blocks. There is no more memory than this.
  * the model: tokens only come out of a real forward pass over the K/V you pointed it at.
  * the clock: every step, copy and swap is charged in virtual seconds (see clock.py).

A note on speed (you can skip this). Recomputing K/V that already exists somewhere would make
this simulator crawl on a laptop, so the engine remembers the K/V it has computed, keyed by the
exact content chain behind each slot. Before reusing anything it checks that every earlier slot
in your block table still holds the content the reused values were computed on. If anything is
off (a freed and overwritten block, a wrong table, a slot nobody wrote), it computes for real,
so your bugs produce exactly the wrong tokens they would on a GPU. The clock always charges the
full work you asked for: the shortcut saves wall time, never virtual time.
"""
from __future__ import annotations

import itertools

import numpy as np

from . import clock
from .api import Emitted, Seq, ServerError, StepResult

BLOCK_SIZE = 16
MAX_MODEL_LEN = 1024
ROOT = 1
MEMO_CAP = 200_000


class KVPool:
    """Physical KV memory: K and V of shape (layers, blocks, BLOCK_SIZE, kv_heads, head_dim)."""

    def __init__(self, cfg, num_blocks: int):
        shape = (cfg.n_layers, num_blocks, BLOCK_SIZE, cfg.n_kv_heads, cfg.head_dim)
        self.block_size = BLOCK_SIZE
        self.num_blocks = num_blocks
        # NaN: attending to a slot nobody wrote poisons the output instead of reading zeros
        self.k = np.full(shape, np.nan)
        self.v = np.full(shape, np.nan)
        # content identity of every slot (0 = never written) and of the slot before it at write time
        self.ident = np.zeros((num_blocks, BLOCK_SIZE), dtype=np.int64)
        self.parent = np.zeros((num_blocks, BLOCK_SIZE), dtype=np.int64)


class Engine:
    block_size = BLOCK_SIZE
    max_model_len = MAX_MODEL_LEN

    def __init__(self, model, *, num_blocks, host_blocks, max_seqs, max_tokens_per_step, recorder):
        self.model = model
        self.num_blocks = num_blocks              # GPU KV blocks your server may use: ids 0..num_blocks-1
        self.host_blocks = host_blocks            # CPU swap space, in blocks
        self.max_seqs = max_seqs                  # rows per step
        self.max_tokens_per_step = max_tokens_per_step
        self.now = 0.0                            # virtual seconds
        self.pool = KVPool(model.cfg, num_blocks)
        cfg = model.cfg
        self._host = {"k": np.zeros((cfg.n_layers, host_blocks, BLOCK_SIZE, cfg.n_kv_heads, cfg.head_dim)),
                      "ident": np.zeros((host_blocks, BLOCK_SIZE), dtype=np.int64)}
        self._host["v"] = np.zeros_like(self._host["k"])
        self._host["parent"] = np.zeros_like(self._host["ident"])
        self._host_free = list(range(host_blocks - 1, -1, -1))
        self._rec = recorder
        self._steps_this_turn = 0
        self._kv_memo: dict[int, np.ndarray] = {}
        self._h_memo: dict[int, np.ndarray] = {}
        self._fresh = itertools.count(-2, -1)    # unique identities for content we can't vouch for
        self.stats = {"steps": 0, "copied_blocks": 0, "swapped_out": 0, "swapped_in": 0,
                      "prefill_tokens": 0, "decode_tokens": 0}

    # ------------------------------------------------------------------ the main call
    def step(self, seqs: list[Seq]) -> StepResult:
        """Run one forward pass over `seqs`. Returns the emitted tokens and the step's cost."""
        self._steps_this_turn += 1
        if self._steps_this_turn > 1:
            raise ServerError("engine.step() called twice in one server.step(). One forward pass per step.")
        written = self._validate(seqs)

        hidden = self._compute(seqs, written)
        cost = clock.step_cost([(s.start_pos, len(s.tokens)) for s in seqs])
        self.now += cost.seconds
        self.stats["steps"] += 1
        for s in seqs:
            if len(s.tokens) == 1 and s.emit:
                self.stats["decode_tokens"] += 1
            else:
                self.stats["prefill_tokens"] += len(s.tokens)

        result = StepResult(duration=cost.seconds)
        emit = [i for i, s in enumerate(seqs) if s.emit]
        if emit:
            logits = self.model.logits(np.stack([hidden[i] for i in emit]))
            for i, row in zip(emit, logits):
                s = seqs[i]
                if not np.all(np.isfinite(row)):
                    raise ServerError(
                        f"request {s.req_id}: attended to a KV slot that was never written (NaN). "
                        f"Some position below {s.start_pos + len(s.tokens)} has no K/V in its block table.")
                tok = int(np.argmax(row))                      # greedy decoding
                finished = self._rec.emit(s.req_id, tok, self.now)
                result.emitted[s.req_id] = Emitted(tok, finished)
        self._rec.step(self.now, cost, seqs)
        return result

    def _compute(self, seqs, written):
        pool, bs = self.pool, BLOCK_SIZE
        L = self.model.cfg.n_layers
        real, real_idx, plans = [], [], []
        hidden = [None] * len(seqs)
        written_flat = np.fromiter((b * bs + o for b, o in written), dtype=np.int64, count=len(written))
        for i, s in enumerate(seqs):
            n, sp = len(s.tokens), s.start_pos
            bt = np.asarray(s.block_table, dtype=np.int64)
            ok, parent = True, ROOT
            if sp > 0:
                p = np.arange(sp)
                b, o = bt[p // bs], p % bs
                ids, par = pool.ident[b, o], pool.parent[b, o]
                ok = bool(ids.all() and par[0] == ROOT and (par[1:] == ids[:-1]).all()
                          and not np.isin(b * bs + o, written_flat).any())
                parent = int(ids[-1])
            chain = []
            for t in s.tokens:
                parent = (hash((parent, t)) & 0x3FFFFFFFFFFFFFFF) | 2 if ok else next(self._fresh)
                chain.append(parent)
            j = 0
            if ok:
                while j < n and chain[j] in self._kv_memo:
                    j += 1
                if s.emit and j == n and chain[-1] not in self._h_memo:
                    j = n - 1
            pos = np.arange(sp, sp + n)
            b, o = bt[pos // bs], pos % bs
            if j:
                kv = np.stack([self._kv_memo[c] for c in chain[:j]], axis=1)   # (L, j, 2, kv, hd)
                pool.k[:, b[:j], o[:j]] = kv[:, :, 0]
                pool.v[:, b[:j], o[:j]] = kv[:, :, 1]
            prev = int(pool.ident[bt[(sp - 1) // bs], (sp - 1) % bs]) if sp > 0 else ROOT
            pool.ident[b, o] = chain
            pool.parent[b, o] = [prev] + chain[:-1]
            if j < n:
                real.append(Seq(s.req_id, s.tokens[j:], sp + j, s.block_table, s.emit))
                real_idx.append(i)
            elif s.emit:
                hidden[i] = self._h_memo[chain[-1]]
            plans.append((ok, chain, j, b, o))
        if real:
            _, last = self.model.forward(pool, real)
            for r, i in enumerate(real_idx):
                hidden[i] = last[r]
                ok, chain, j, b, o = plans[i]
                if not ok:
                    continue
                if len(self._kv_memo) > MEMO_CAP:
                    self._kv_memo.clear()
                    self._h_memo.clear()
                kv = np.stack([pool.k[:, b[j:], o[j:]], pool.v[:, b[j:], o[j:]]], axis=2)  # (L, m, 2, kv, hd)
                for m, c in enumerate(chain[j:]):
                    self._kv_memo[c] = kv[:, m].copy()
                self._h_memo[chain[-1]] = last[r].copy()
        return hidden

    # ------------------------------------------------------------------ memory operations
    def copy_blocks(self, pairs: list[tuple[int, int]]) -> None:
        """Copy whole blocks src -> dst on the GPU (for copy-on-write). Charged on the clock."""
        p = self.pool
        for src, dst in pairs:
            self._check_block(src, "copy_blocks")
            self._check_block(dst, "copy_blocks")
            p.k[:, dst], p.v[:, dst] = p.k[:, src], p.v[:, src]
            p.ident[dst], p.parent[dst] = p.ident[src], p.parent[src]
        self.now += clock.copy_cost(len(pairs), BLOCK_SIZE)
        self.stats["copied_blocks"] += len(pairs)

    def swap_out(self, blocks: list[int]) -> list[int]:
        """Copy GPU blocks to host memory over PCIe. Returns host handles; the GPU blocks are
        yours to reuse afterwards. Charged on the clock."""
        if len(blocks) > len(self._host_free):
            raise ServerError(f"swap_out of {len(blocks)} blocks, but only {len(self._host_free)} host blocks are free")
        p, H, handles = self.pool, self._host, []
        for b in blocks:
            self._check_block(b, "swap_out")
            h = self._host_free.pop()
            H["k"][:, h], H["v"][:, h] = p.k[:, b], p.v[:, b]
            H["ident"][h], H["parent"][h] = p.ident[b], p.parent[b]
            handles.append(h)
        self.now += clock.swap_cost(len(blocks), BLOCK_SIZE)
        self.stats["swapped_out"] += len(blocks)
        return handles

    def swap_in(self, handles: list[int], blocks: list[int]) -> None:
        """Copy host blocks back into the given GPU blocks, and release the handles."""
        if len(handles) != len(blocks):
            raise ServerError("swap_in needs one GPU block per handle")
        p, H = self.pool, self._host
        for h, b in zip(handles, blocks):
            self._check_block(b, "swap_in")
            if h in self._host_free or not (0 <= h < self.host_blocks):
                raise ServerError(f"swap_in of host handle {h}, which is not in use")
            p.k[:, b], p.v[:, b] = H["k"][:, h], H["v"][:, h]
            p.ident[b], p.parent[b] = H["ident"][h], H["parent"][h]
            self._host_free.append(h)
        self.now += clock.swap_cost(len(blocks), BLOCK_SIZE)
        self.stats["swapped_in"] += len(blocks)

    def drop_swapped(self, handles: list[int]) -> None:
        """Release host handles without copying them back (free)."""
        for h in handles:
            if h in self._host_free or not (0 <= h < self.host_blocks):
                raise ServerError(f"drop_swapped of host handle {h}, which is not in use")
            self._host_free.append(h)

    @property
    def free_host_blocks(self) -> int:
        return len(self._host_free)

    # ------------------------------------------------------------------ rules
    def _check_block(self, b, where):
        if not (isinstance(b, (int, np.integer)) and 0 <= b < self.num_blocks):
            raise ServerError(f"{where}: block id {b!r} is not in 0..{self.num_blocks - 1}")

    def _validate(self, seqs):
        if not seqs:
            raise ServerError("engine.step([]) with no work. Return False from step() instead.")
        if len(seqs) > self.max_seqs:
            raise ServerError(f"{len(seqs)} sequences in one step; the limit is {self.max_seqs}")
        total = sum(len(s.tokens) for s in seqs)
        if total > self.max_tokens_per_step:
            raise ServerError(f"{total} tokens in one step; the limit is {self.max_tokens_per_step} (max_tokens_per_step)")
        seen, written = set(), {}
        for s in seqs:
            if s.req_id in seen:
                raise ServerError(f"request {s.req_id} appears twice in one step")
            seen.add(s.req_id)
            self._rec.check_active(s.req_id, s.emit)
            if not s.tokens:
                raise ServerError(f"request {s.req_id}: empty token list")
            if s.start_pos < 0:
                raise ServerError(f"request {s.req_id}: negative start_pos")
            end = s.start_pos + len(s.tokens)
            if end > MAX_MODEL_LEN:
                raise ServerError(f"request {s.req_id}: position {end - 1} is past max_model_len {MAX_MODEL_LEN}")
            need = (end + BLOCK_SIZE - 1) // BLOCK_SIZE
            if len(s.block_table) < need:
                raise ServerError(
                    f"request {s.req_id}: block_table has {len(s.block_table)} blocks but positions up to "
                    f"{end - 1} need {need}")
            for b in s.block_table[:need]:
                self._check_block(b, f"request {s.req_id}")
            for p in range(s.start_pos, end):
                key = (s.block_table[p // BLOCK_SIZE], p % BLOCK_SIZE)
                if key in written:
                    raise ServerError(
                        f"requests {written[key]} and {s.req_id} both write block {key[0]} slot {key[1]} "
                        f"in the same step. Two sequences are sharing a block that one of them is writing to.")
                written[key] = s.req_id
        return written
