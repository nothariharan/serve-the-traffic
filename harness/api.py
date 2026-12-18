"""The contract between your server and the engine. Read this file first.

Your server sees requests arrive, and every time the harness asks it to `step()`, it decides
what the GPU does next: which requests run, which tokens of each one are fed in, and which KV
blocks hold their keys and values. Then it calls `engine.step(seqs)` once.

The engine does the math. Your server does everything else.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Request:
    """A request as a real serving engine sees it.

    You know the prompt and the client's max_tokens cap. You do NOT know how many tokens the
    model will actually produce: like a real model hitting end-of-sequence, the engine tells you
    when a request is finished.
    """
    id: str
    prompt: tuple[int, ...]
    max_tokens: int
    arrival: float                 # virtual seconds


@dataclass
class Seq:
    """One row of work in an engine step.

    tokens       the tokens to feed this step. They sit at positions start_pos .. start_pos+len-1.
                 A whole prompt (prefill), a slice of it (chunked prefill), or one token (decode).
    start_pos    the position of tokens[0] in the request's sequence. Every position before it
                 must already have correct K/V in the blocks listed in block_table.
    block_table  physical KV block ids. Position p lives in block_table[p // BLOCK_SIZE] at slot
                 p % BLOCK_SIZE. It must cover every position up to start_pos+len(tokens)-1.
    emit         True if the model output after the last token is the request's next generated
                 token. False for a prefill chunk that does not reach the end of the prompt yet.
    """
    req_id: str
    tokens: list[int]
    start_pos: int
    block_table: list[int]
    emit: bool = True


@dataclass
class Emitted:
    token: int
    finished: bool                 # the request is done; free (or keep) its blocks as you like


@dataclass
class StepResult:
    emitted: dict[str, Emitted] = field(default_factory=dict)   # only for seqs with emit=True
    duration: float = 0.0          # virtual seconds this step cost


class ServerError(Exception):
    """Raised by the engine when the server breaks a rule. The message says which one."""


class Server(ABC):
    def __init__(self, engine):
        self.engine = engine

    @abstractmethod
    def add_request(self, req: Request) -> None:
        """A new request has arrived (engine.now >= req.arrival)."""

    @abstractmethod
    def step(self) -> bool:
        """Do one scheduling iteration and call engine.step(...) at most once.

        Return True if you did work. Return False only if there is nothing you can run right
        now: the harness then moves the clock to the next arrival. Returning False while you
        still hold unfinished requests and no more are coming is a deadlock, and fails the run.
        """
