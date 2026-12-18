"""YOUR server. Right now it is a copy of naive_server.py.

Run it:      python serve.py run --server mine --workload w1
Run all:     python serve.py all --server mine

Change anything you like in this file (or split it into several files under server/). The only
rules are in harness/api.py: one engine.step() per step(), stay inside the KV pool, and the
tokens must come out exactly as the reference says. Before every change, write your prediction
in DIAGNOSIS.md.
"""
from collections import deque

from harness.api import Request, Seq, Server


class Running:
    def __init__(self, req: Request, blocks: list[int]):
        self.req = req
        self.blocks = blocks
        self.out: list[int] = []
        self.done = False


class MyServer(Server):
    def __init__(self, engine):
        super().__init__(engine)
        self.waiting: deque[Request] = deque()
        self.free = list(range(engine.num_blocks))
        self.batch: list[Running] = []

    def add_request(self, req: Request) -> None:
        self.waiting.append(req)

    def _start_batch(self) -> None:
        # Take whoever is waiting, first come first served. Reserve room for the longest answer
        # each request is allowed (prompt + max_tokens), because we can't know its real length.
        while self.waiting and len(self.batch) < self.engine.max_seqs:
            req = self.waiting[0]
            need = -(-(len(req.prompt) + req.max_tokens) // self.engine.block_size)
            if need > len(self.free):
                break
            self.waiting.popleft()
            self.batch.append(Running(req, [self.free.pop() for _ in range(need)]))

    def step(self) -> bool:
        if not self.batch:
            self._start_batch()          # a new batch only starts when the old one is completely done
            if not self.batch:
                return False

        # Every step, feed each sequence's whole text again from position 0: the prompt plus
        # everything generated so far. The model recomputes all of it to get one new token.
        seqs, budget = [], self.engine.max_tokens_per_step
        live = [r for r in self.batch if not r.done]
        for r in live:
            tokens = list(r.req.prompt) + r.out
            if len(tokens) > budget:
                break
            seqs.append(Seq(r.req.id, tokens, 0, r.blocks, emit=True))
            budget -= len(tokens)
        self.batch = [r for r in self.batch if r not in live[: len(seqs)]] + live[: len(seqs)]  # rotate

        result = self.engine.step(seqs)
        by_id = {r.req.id: r for r in self.batch}
        for rid, e in result.emitted.items():
            r = by_id[rid]
            r.out.append(e.token)
            r.done = e.finished

        if all(r.done for r in self.batch):
            for r in self.batch:
                self.free.extend(r.blocks)
            self.batch = []
        return True
