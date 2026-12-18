"""SentencePiece-style BPE tokenizer for stories260K (512 tokens), ported from llama2.c.

Workloads ship pre-tokenized, so the harness never needs this. It is here so you can read what
the requests say (`python serve.py peek ...`) and play with the model (`python serve.py demo`).
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

TOKENIZER = Path(__file__).parent / "weights" / "tok512.bin"
BOS, EOS = 1, 2


class Tokenizer:
    def __init__(self, path: Path = TOKENIZER, vocab_size: int = 512):
        raw = path.read_bytes()
        (self.max_len,) = struct.unpack_from("i", raw, 0)
        off, self.pieces, self.scores = 4, [], []
        for _ in range(vocab_size):
            score, n = struct.unpack_from("fi", raw, off)
            off += 8
            self.pieces.append(raw[off:off + n].decode("utf-8", errors="replace"))
            self.scores.append(score)
            off += n
        self.lookup = {p: i for i, p in enumerate(self.pieces)}

    def encode(self, text: str, bos: bool = True) -> list[int]:
        ids = []
        if text:
            ids.append(self.lookup[" "])  # add_dummy_prefix, as SentencePiece does
        for ch in text:
            if ch in self.lookup:
                ids.append(self.lookup[ch])
            else:
                ids.extend(b + 3 for b in ch.encode("utf-8"))  # byte fallback
        while True:
            best = (-1e10, -1, -1)
            for i in range(len(ids) - 1):
                j = self.lookup.get(self.pieces[ids[i]] + self.pieces[ids[i + 1]], -1)
                if j != -1 and self.scores[j] > best[0]:
                    best = (self.scores[j], j, i)
            if best[2] == -1:
                break
            _, j, i = best
            ids[i:i + 2] = [j]
        return ([BOS] if bos else []) + ids

    def decode(self, ids: list[int]) -> str:
        out, prev = [], None
        for t in ids:
            p = self.pieces[t]
            if prev == BOS and p.startswith(" "):
                p = p[1:]
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", p)
            if m:
                p = chr(int(m.group(1), 16))
            if t not in (BOS, EOS):
                out.append(p)
            prev = t
        return "".join(out)
