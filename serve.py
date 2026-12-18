"""serve.py: the command line for the challenge.

  python serve.py run   --server naive --workload w2       one workload, full report
  python serve.py all   --server mine                      every public workload, scoreboard
  python serve.py peek  w4                                 what does this traffic look like?
  python serve.py demo  "Once upon a time"                 talk to the model
  python serve.py run   --server mine --workload w5 --log w5_steps.csv   per-step log for plots
  python serve.py run   --server mine --workload w4 --limit 20           first 20 requests only
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # tiny matrices: threads only add overhead

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
os.system("")  # turns on ANSI colours in Windows terminals

from harness.api import Server  # noqa: E402
from harness.run import load_workload, run  # noqa: E402

USE_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def c(s, code):
    return f"\033[{code}m{s}\033[0m" if USE_COLOR else str(s)


GREEN, RED, YEL, DIM, BOLD, CYAN = "32", "31", "33", "2", "1", "36"
SERVERS = {"naive": "server/naive_server.py", "mine": "server/my_server.py"}


def load_server(spec: str):
    path, _, cls_name = spec.partition(":")
    path = ROOT / SERVERS.get(path, path)
    mod_spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    if cls_name:
        return getattr(mod, cls_name)
    found = [o for o in vars(mod).values()
             if inspect.isclass(o) and issubclass(o, Server) and o is not Server and o.__module__ == mod.__name__]
    if len(found) != 1:
        raise SystemExit(f"{path.name}: expected exactly one Server subclass, found {len(found)}. Use file.py:ClassName")
    return found[0]


def ms(x):
    return "   -   " if x != x else (f"{x * 1e3:6.0f} ms" if x < 10 else f"{x:6.1f} s ")


def report(res, server_name):
    m = res.metrics
    slo = m["slo"]
    status = {"PASS": c(" PASS ", "42;30"), "WRONG": c(" WRONG ", "41;97"), "DNF": c(" DNF ", "43;30"),
              "ERROR": c(" ERROR ", "41;97")}[res.status]
    bar_n = int(round(m["slo_attainment"] * 30))
    bar = c("█" * bar_n, GREEN if m["slo_attainment"] >= 0.9 else YEL if m["slo_attainment"] >= 0.5 else RED) + c("░" * (30 - bar_n), DIM)
    ok = lambda v, lim: c(ms(v), GREEN if v <= lim else RED)
    print()
    print(c(f"  ┌─ {res.workload} ", BOLD) + c(f"· server: {server_name} ", DIM) + c("─" * max(4, 44 - len(res.workload) - len(server_name)), DIM))
    print(f"  │ correctness   {status}  {m['finished']}/{m['requests']} requests finished")
    if res.message:
        for line in res.message.splitlines():
            print(f"  │   {c(line, RED if res.status != 'PASS' else DIM)}")
    print(f"  │ SLO met       {bar} {m['slo_attainment'] * 100:5.1f} %   "
          + c(f"(TTFT ≤ {ms(slo['ttft']).strip()}, no stall > {ms(slo['max_gap']).strip()})", DIM))
    print(f"  │ throughput    {m['throughput']:8.0f} tok/s")
    print(f"  │ TTFT          p50 {ms(m['ttft_p50'])}   p95 {ok(m['ttft_p95'], slo['ttft'])}")
    print(f"  │ TPOT          p50 {ms(m['tpot_p50'])}   p95 {ms(m['tpot_p95'])}")
    print(f"  │ worst stall   p95 {ok(m['stall_p95'], slo['max_gap'])}   max {ms(m['stall_max'])}")
    print(f"  │ KV blocks     peak {m['peak_blocks']:4d} / {m['kv_blocks']} referenced by running requests")
    print(f"  │ GPU           busy {m['gpu_busy'] * 100:4.0f} %   memory-bound steps {m['memory_bound_steps'] * 100:4.0f} %   "
          f"steps {m['steps']}")
    print(f"  │ tokens        prefill {m['prefill_tokens']:,}   decode {m['decode_tokens']:,}"
          + (f"   copied {m['copied_blocks']}" if m['copied_blocks'] else "")
          + (f"   swapped {m['swapped_out']}" if m['swapped_out'] else ""))
    print(c(f"  └─ virtual time {m['virtual_time']:.1f} s · wall {res.wall:.1f} s", DIM))


def cmd_run(a):
    cls = load_server(a.server)
    wl = load_workload(a.workload)
    if a.limit:
        keep = {r["id"] for r in wl["requests"][: a.limit]}
        wl["requests"] = [r for r in wl["requests"] if r["id"] in keep and r.get("after", next(iter(keep))) in keep]
    log = [] if a.log else None
    res = run(cls, wl, step_log=log)
    report(res, a.server)
    if a.log:
        with open(a.log, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_end_s", "seqs", "decode_seqs", "prefill_tokens", "step_ms", "bound", "live_blocks"])
            w.writerows(log)
        print(c(f"  per-step log written to {a.log}", DIM))
    return res


def cmd_all(a):
    cls = load_server(a.server)
    rows = []
    for p in sorted((ROOT / "workloads").glob("w*.json")):
        res = run(cls, json.loads(p.read_text()))
        report(res, a.server)
        rows.append(res)
    print()
    print(c("  scoreboard", BOLD) + c(f" · {a.server}", DIM))
    print(c("  workload              status   SLO met   throughput   TTFT p95   stall p95", DIM))
    for r in rows:
        m = r.metrics
        col = GREEN if r.status == "PASS" else RED
        print(f"  {r.workload:<20}  {c(f'{r.status:<6}', col)}  {m['slo_attainment'] * 100:6.1f} %  {m['throughput']:8.0f}/s  "
              f"{ms(m['ttft_p95'])}  {ms(m['stall_p95'])}")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{Path(a.server).stem}.json").write_text(json.dumps(
        [{"workload": r.workload, "status": r.status, "message": r.message, **r.metrics} for r in rows], indent=1))
    print(c(f"\n  saved results/{Path(a.server).stem}.json", DIM))
    if any(r.status != "PASS" for r in rows):
        sys.exit(1)


def cmd_peek(a):
    from model.tokenizer import Tokenizer
    import numpy as np
    wl = load_workload(a.workload)
    tk = Tokenizer()
    reqs = wl["requests"]
    P = np.array([len(r["prompt"]) for r in reqs])
    O = np.array([r["n_out"] for r in reqs])
    arr = [r["arrival"] for r in reqs if "after" not in r]
    print(c(f"\n  {wl['name']}: {wl['title']}", BOLD))
    print(f"  {wl['description']}\n")
    print(f"  requests       {len(reqs)}" + (f"  ({sum('after' in r for r in reqs)} are follow-ups sent after an earlier reply)" if any('after' in r for r in reqs) else ""))
    if arr:
        print(f"  arrivals       {min(arr):.2f} s → {max(arr):.2f} s")
    print(f"  prompt tokens  min {P.min()}  median {int(np.median(P))}  max {P.max()}")
    print(f"  max_tokens     {sorted(set(r['max_tokens'] for r in reqs))}")
    print(f"  GPU            {wl['kv_blocks']} KV blocks × 16 tokens, {wl.get('host_blocks', 0)} host blocks, "
          f"≤ {wl['max_seqs']} seqs and ≤ {wl['max_tokens_per_step']} tokens per step")
    print(f"  SLO            TTFT ≤ {wl['slo']['ttft']} s, no gap between tokens > {wl['slo']['max_gap']} s")
    print(c("\n  (actual output lengths are hidden from your server, as in real serving)", DIM))
    for r in reqs[: a.n]:
        text = tk.decode(r["prompt"]).replace("\n", " ")
        print(c(f"\n  {r['id']} · t={r.get('arrival', 0):.2f}s · {len(r['prompt'])} tokens", CYAN))
        print("  " + (text[:220] + " …" if len(text) > 220 else text))


def cmd_demo(a):
    import numpy as np
    from harness.api import Seq
    from harness.engine import KVPool
    from harness.run import get_model
    from model.tokenizer import Tokenizer
    m, tk = get_model(), Tokenizer()
    ids = tk.encode(a.prompt)
    pool = KVPool(m.cfg, 64)
    bt = list(range(64))
    out = [int(np.argmax(m.forward(pool, [Seq("demo", ids, 0, bt)])[0][0]))]
    for _ in range(a.n - 1):
        out.append(int(np.argmax(m.forward(pool, [Seq("demo", [out[-1]], len(ids) + len(out) - 1, bt)])[0][0])))
    print(c(tk.decode(ids), BOLD) + tk.decode(ids[-1:] + out)[len(tk.decode(ids[-1:])):])


def main():
    ap = argparse.ArgumentParser(description="Serve the traffic: the L1 final challenge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--server", default="mine")
    r.add_argument("--workload", required=True)
    r.add_argument("--log", help="write a per-step CSV")
    r.add_argument("--limit", type=int, help="only the first N requests (for debugging)")
    al = sub.add_parser("all")
    al.add_argument("--server", default="mine")
    pk = sub.add_parser("peek")
    pk.add_argument("workload")
    pk.add_argument("-n", type=int, default=3)
    d = sub.add_parser("demo")
    d.add_argument("prompt", nargs="?", default="Once upon a time")
    d.add_argument("-n", type=int, default=80)
    a = ap.parse_args()
    {"run": cmd_run, "all": cmd_all, "peek": cmd_peek, "demo": cmd_demo}[a.cmd](a)


if __name__ == "__main__":
    main()
