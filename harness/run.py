"""The harness: replays a workload against a server, checks every token, measures everything."""
from __future__ import annotations

import heapq
import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .api import Request, ServerError
from .engine import Engine

ROOT = Path(__file__).resolve().parent.parent
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        from model.llama import TinyLlama
        _MODEL = TinyLlama()
    return _MODEL


def load_workload(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.exists():
        matches = sorted((ROOT / "workloads").glob(f"{name_or_path}*.json"))
        if not matches:
            raise SystemExit(f"no workload matching '{name_or_path}' in workloads/")
        p = matches[0]
    return json.loads(p.read_text())


@dataclass
class ReqState:
    spec: dict
    arrival: float | None = None
    times: list[float] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    wrong_at: int | None = None
    tie: bool = False
    finished: bool = False


class Recorder:
    """Watches the engine: checks each token against the reference and keeps the timings."""

    def __init__(self, workload, step_log=None):
        self.req = {r["id"]: ReqState(r) for r in workload["requests"]}
        self.on_finish = None
        self.steps = 0
        self.busy = 0.0
        self.bound = {"compute": 0, "memory": 0}
        self.peak_blocks = 0
        self._live_tables: dict[str, set] = {}
        self.step_log = step_log

    def check_active(self, rid, emit):
        st = self.req.get(rid)
        if st is None or st.arrival is None:
            raise ServerError(f"request {rid!r} has not arrived")
        if st.finished:
            raise ServerError(f"request {rid} is already finished; drop it from your batch")

    def emit(self, rid, tok, now) -> bool:
        st = self.req[rid]
        i = len(st.tokens)
        exp = st.spec["expected"]
        st.tokens.append(tok)
        st.times.append(now)
        if st.wrong_at is None and not st.tie and tok != exp[i]:
            if i in st.spec.get("ties", []):
                st.tie = True          # reference was a near-tie here; stop checking this request
            else:
                st.wrong_at = i
        if len(st.tokens) == st.spec["n_out"]:
            st.finished = True
            self._live_tables.pop(rid, None)
            if self.on_finish:
                self.on_finish(rid, now)
        return st.finished

    def step(self, now, cost, seqs):
        self.steps += 1
        self.busy += cost.seconds
        self.bound[cost.bound] += 1
        for s in seqs:
            if not self.req[s.req_id].finished:
                need = (s.start_pos + len(s.tokens) + 15) // 16
                self._live_tables[s.req_id] = set(s.block_table[:need])
        live = set().union(*self._live_tables.values()) if self._live_tables else set()
        self.peak_blocks = max(self.peak_blocks, len(live))
        if self.step_log is not None:
            pre = sum(len(s.tokens) for s in seqs if not (len(s.tokens) == 1 and s.emit))
            dec = sum(1 for s in seqs if len(s.tokens) == 1 and s.emit)
            self.step_log.append((round(now, 6), len(seqs), dec, pre, round(cost.seconds * 1e3, 3),
                                  cost.bound, len(live)))


@dataclass
class Result:
    workload: str
    status: str                      # PASS, WRONG, DNF, ERROR
    message: str = ""
    metrics: dict = field(default_factory=dict)
    wall: float = 0.0


def run(server_cls, workload: dict, *, step_log=None) -> Result:
    t0 = time.time()
    model = get_model()
    rec = Recorder(workload, step_log)
    eng = Engine(model, num_blocks=workload["kv_blocks"], host_blocks=workload.get("host_blocks", 0),
                 max_seqs=workload["max_seqs"], max_tokens_per_step=workload["max_tokens_per_step"],
                 recorder=rec)
    server = server_cls(eng)

    heap = []                                   # (arrival, order, id)
    children: dict[str, list[dict]] = {}
    for i, r in enumerate(workload["requests"]):
        if "after" in r:
            children.setdefault(r["after"], []).append(r)
        else:
            heapq.heappush(heap, (r["arrival"], i, r["id"]))

    def on_finish(rid, now):
        for c in children.get(rid, []):
            heapq.heappush(heap, (now + c["delay"], len(heap) + 10**6, c["id"]))
    rec.on_finish = on_finish

    total = len(workload["requests"])
    deadline = workload["deadline"]
    status, msg = "PASS", ""
    try:
        while True:
            while heap and heap[0][0] <= eng.now:
                arr, _, rid = heapq.heappop(heap)
                st = rec.req[rid]
                st.arrival = arr
                server.add_request(Request(rid, tuple(st.spec["prompt"]), st.spec["max_tokens"], arr))
            done = sum(s.finished for s in rec.req.values())
            if done == total:
                break
            if eng.now > deadline:
                status, msg = "DNF", f"ran past the {deadline:.0f} s deadline with {total - done}/{total} requests unfinished"
                break
            eng._steps_this_turn = 0
            if not server.step():
                if heap:
                    eng.now = max(eng.now, heap[0][0])
                else:
                    raise ServerError(f"deadlock: step() returned False but {total - done} requests are unfinished "
                                      f"and nothing else is arriving")
    except ServerError as e:
        status, msg = "ERROR", f"rule broken at t={eng.now:.3f}s: {e}"
    except Exception:
        status, msg = "ERROR", "your server crashed:\n" + traceback.format_exc(limit=6)

    wrong = [(rid, s) for rid, s in rec.req.items() if s.wrong_at is not None]
    if status == "PASS" and wrong:
        rid, s = wrong[0]
        status = "WRONG"
        msg = (f"{len(wrong)} request(s) produced wrong tokens. First: {rid}, generated token #{s.wrong_at} "
               f"(sequence position {len(s.spec['prompt']) + s.wrong_at}). The model read the wrong K/V "
               f"for some earlier position, or was fed the wrong tokens.")
    res = Result(workload["name"], status, msg, metrics(rec, workload, eng), time.time() - t0)
    return res


def metrics(rec, workload, eng) -> dict:
    slo = workload["slo"]
    ttft, tpot, gap, ok = [], [], [], []
    out_tok, last, first_arr = 0, 0.0, None
    for s in rec.req.values():
        if s.arrival is None:
            continue
        first_arr = s.arrival if first_arr is None else min(first_arr, s.arrival)
        out_tok += len(s.tokens)
        if not s.finished:
            ok.append(False)
            continue
        t = s.times
        ttft.append(t[0] - s.arrival)
        gaps = np.diff(t) if len(t) > 1 else np.array([0.0])
        tpot.append(float(gaps.mean()))
        gap.append(float(gaps.max()))
        last = max(last, t[-1])
        ok.append(ttft[-1] <= slo["ttft"] and gap[-1] <= slo["max_gap"])
    total = len(rec.req)
    span = max(last - (first_arr or 0.0), 1e-9)
    pct = lambda a, q: float(np.percentile(a, q)) if a else float("nan")
    return {
        "requests": total,
        "finished": sum(s.finished for s in rec.req.values()),
        "slo_attainment": sum(ok) / total,
        "throughput": out_tok / span,
        "ttft_p50": pct(ttft, 50), "ttft_p95": pct(ttft, 95),
        "tpot_p50": pct(tpot, 50), "tpot_p95": pct(tpot, 95),
        "stall_p95": pct(gap, 95), "stall_max": max(gap) if gap else float("nan"),
        "slo": slo,
        "steps": rec.steps,
        "gpu_busy": rec.busy / max(eng.now, 1e-9),
        "memory_bound_steps": rec.bound["memory"] / max(rec.steps, 1),
        "peak_blocks": rec.peak_blocks, "kv_blocks": workload["kv_blocks"],
        "prefill_tokens": eng.stats["prefill_tokens"], "decode_tokens": eng.stats["decode_tokens"],
        "copied_blocks": eng.stats["copied_blocks"], "swapped_out": eng.stats["swapped_out"],
        "virtual_time": eng.now,
    }
