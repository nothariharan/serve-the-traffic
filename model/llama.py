"""The stand-in model: a tiny Llama (Karpathy's stories260K) in NumPy.

It is small enough to run thousands of engine steps per minute on a laptop, and it is a real
pretrained transformer: RoPE, RMSNorm, SwiGLU and grouped-query attention (8 query heads share
4 KV heads), the same building blocks as Llama 3 and Qwen3. It was trained on TinyStories, so
its outputs read like (strange) children's stories.

You do not need to edit this file. You do need to understand `forward`, because it is how your
server's decisions turn into tokens: it reads and writes K/V through the block tables you give it.

Weights: https://huggingface.co/karpathy/tinyllamas (MIT licence, llama2.c format).
Compute is float64 so that batching never changes a greedy token (see the README, "batch
invariance").
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).parent / "weights" / "stories260K.bin"


@dataclass(frozen=True)
class Config:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


class TinyLlama:
    def __init__(self, path: Path = WEIGHTS):
        raw = path.read_bytes()
        dim, hidden, n_layers, n_heads, n_kv, vocab, seq_len = struct.unpack("7i", raw[:28])
        shared = vocab > 0
        vocab = abs(vocab)
        self.cfg = cfg = Config(dim, hidden, n_layers, n_heads, n_kv, vocab, seq_len)
        w = np.frombuffer(raw, dtype=np.float32, offset=28).astype(np.float64)
        hd, kv_dim = cfg.head_dim, n_kv * cfg.head_dim
        off = 0

        def take(*shape):
            nonlocal off
            n = int(np.prod(shape))
            out = w[off:off + n].reshape(shape)
            off += n
            return out

        self.tok_emb = take(vocab, dim)
        self.rms_att = take(n_layers, dim)
        self.wq = take(n_layers, dim, dim)
        self.wk = take(n_layers, kv_dim, dim)
        self.wv = take(n_layers, kv_dim, dim)
        self.wo = take(n_layers, dim, dim)
        self.rms_ffn = take(n_layers, dim)
        self.w1 = take(n_layers, hidden, dim)
        self.w2 = take(n_layers, dim, hidden)
        self.w3 = take(n_layers, hidden, dim)
        self.rms_final = take(dim)
        off += seq_len * hd  # legacy RoPE tables, unused
        self.wcls = self.tok_emb if shared else take(vocab, dim)
        self.inv_freq = 1.0 / (10000.0 ** (np.arange(0, hd, 2) / hd))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _rmsnorm(x, g):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * g

    def _rope(self, x, pos):
        """x: (T, heads, head_dim), pos: (T,). Rotates consecutive pairs, as llama2.c does."""
        ang = pos[:, None] * self.inv_freq[None, :]          # (T, hd/2)
        cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = x0 * cos - x1 * sin
        out[..., 1::2] = x0 * sin + x1 * cos
        return out

    # ------------------------------------------------------------------ forward
    def forward(self, pool, seqs):
        """Run one engine step.

        pool: harness.kvpool.KVPool, holds K and V as (layers, blocks, block_size, kv_heads, head_dim).
        seqs: list of harness.api.Seq. For each one, the tokens are placed at positions
              start_pos .. start_pos+len-1, their K/V are written into the slots that the
              block table maps those positions to, and each new token attends to every
              position up to and including its own, read back through the block table.

        Returns (logits, hidden) of the last new token of every seq: (len(seqs), vocab) and
        (len(seqs), dim).
        """
        cfg, bs = self.cfg, pool.block_size
        hd, nh, nkv = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
        group = nh // nkv
        scale = 1.0 / np.sqrt(hd)

        toks = np.concatenate([np.asarray(s.tokens, dtype=np.int64) for s in seqs])
        pos = np.concatenate([np.arange(s.start_pos, s.start_pos + len(s.tokens)) for s in seqs])
        lens = [len(s.tokens) for s in seqs]
        starts = np.cumsum([0] + lens)
        # physical slot of every new token: block_table[pos // bs], offset pos % bs
        blk = np.concatenate([np.asarray(s.block_table, dtype=np.int64)[
            np.arange(s.start_pos, s.start_pos + len(s.tokens)) // bs] for s in seqs])
        slot = pos % bs

        # decode rows (one new token) are batched together with a padded gather + mask
        dec = [i for i, n in enumerate(lens) if n == 1]
        if dec:
            dec_rows = starts[dec]
            ctxs = np.array([seqs[i].start_pos + 1 for i in dec])
            nb = int((ctxs.max() + bs - 1) // bs)
            dec_bt = np.zeros((len(dec), nb), dtype=np.int64)
            for j, i in enumerate(dec):
                t = seqs[i].block_table[: (ctxs[j] + bs - 1) // bs]
                dec_bt[j, : len(t)] = t
            dec_mask = np.arange(nb * bs)[None, :] >= ctxs[:, None]

        x = self.tok_emb[toks]                                   # (T, dim)
        for l in range(cfg.n_layers):
            h = self._rmsnorm(x, self.rms_att[l])
            q = (h @ self.wq[l].T).reshape(-1, nh, hd)
            k = (h @ self.wk[l].T).reshape(-1, nkv, hd)
            v = (h @ self.wv[l].T).reshape(-1, nkv, hd)
            q, k = self._rope(q, pos), self._rope(k, pos)
            pool.k[l, blk, slot] = k                              # write this step's K/V first
            pool.v[l, blk, slot] = v

            # GQA: query heads are grouped by the KV head they share, (kv, group, ...)
            att = np.empty((len(toks), nh, hd))
            if dec:                                               # all 1-token rows at once
                K = pool.k[l, dec_bt].reshape(len(dec), -1, nkv, hd)  # (D, ctx_max, kv, hd)
                V = pool.v[l, dec_bt].reshape(len(dec), -1, nkv, hd)
                V = np.where(dec_mask[:, :, None, None], 0.0, V)      # padding may hold NaN
                qd = q[dec_rows].reshape(len(dec), nkv, group, hd)
                sc = (qd @ K.transpose(0, 2, 3, 1)) * scale           # (D, kv, group, ctx)
                sc = np.where(dec_mask[:, None, None, :], -np.inf, sc)
                sc = np.exp(sc - sc.max(axis=-1, keepdims=True))
                sc /= sc.sum(axis=-1, keepdims=True)
                att[dec_rows] = (sc @ V.transpose(0, 2, 1, 3)).reshape(len(dec), nh, hd)
            for i, s in enumerate(seqs):
                if lens[i] == 1:
                    continue
                a, b = starts[i], starts[i + 1]
                ctx = s.start_pos + lens[i]
                bt = np.asarray(s.block_table[: (ctx + bs - 1) // bs], dtype=np.int64)
                K = pool.k[l, bt].reshape(-1, nkv, hd)[:ctx]          # (ctx, kv, hd)
                V = pool.v[l, bt].reshape(-1, nkv, hd)[:ctx]
                Q = q[a:b].reshape(-1, nkv, group, hd).transpose(1, 2, 0, 3)   # (kv, group, t, hd)
                sc = (Q @ K.transpose(1, 2, 0)[:, None]) * scale              # (kv, group, t, ctx)
                causal = np.arange(ctx)[None, :] > pos[a:b][:, None]          # future positions
                sc = np.where(causal, -np.inf, sc)
                sc = np.exp(sc - sc.max(axis=-1, keepdims=True))
                sc /= sc.sum(axis=-1, keepdims=True)
                out = sc @ V.transpose(1, 0, 2)[:, None]                      # (kv, group, t, hd)
                att[a:b] = out.transpose(2, 0, 1, 3).reshape(-1, nh, hd)
            x = x + att.reshape(-1, nh * hd) @ self.wo[l].T

            h = self._rmsnorm(x, self.rms_ffn[l])
            g = h @ self.w1[l].T
            x = x + ((g / (1.0 + np.exp(-g))) * (h @ self.w3[l].T)) @ self.w2[l].T

        last = x[starts[1:] - 1]
        return self.logits(last), last

    def logits(self, last_hidden):
        return self._rmsnorm(last_hidden, self.rms_final) @ self.wcls.T
