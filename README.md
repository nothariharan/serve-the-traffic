<div align="center">

```
   ____                        _   _            _             __  __ _
  / ___|  ___ _ ____   _____  | |_| |__   ___  | |_ _ __ __ _ / _|/ _(_) ___
  \___ \ / _ \ '__\ \ / / _ \ | __| '_ \ / _ \ | __| '__/ _` | |_| |_| |/ __|
   ___) |  __/ |   \ V /  __/ | |_| | | |  __/ | |_| | | (_| |  _|  _| | (__
  |____/ \___|_|    \_/ \___|  \__|_| |_|\___|  \__|_|  \__,_|_| |_| |_|\___|
```

**Level 1 · Final challenge · LLM inference mentorship**

*The model is fine. The server is not. You're on call.*

`your own pace` · `about 5 days` · `then a 15-minute oral` · `laptop CPU, no GPU needed`

</div>

---

## 📟 Monday, 09:12

You've just joined **Bedtime Labs** as an inference engineer. Bedtime Labs serves one model,
a story-writer, to a lot of apps: help desks, writing assistants, document summarisers, a
storytelling app with live streaming, and (since last month) a fleet of coding agents.

The model team shipped a good model. The serving team was one intern, who left you
`naive_server.py`, a Slack message that says *"it works!!"*, and five open incident tickets.

It does work: every token it produces is correct. It's also slow, wasteful, and it falls over
under real traffic. Your job this week is to **make it serve the traffic**, one ticket at a time,
and to explain what was wrong each time. That second part matters more than the first.

> Every technique you need is in the L1 handbook. Nobody will tell you which ticket needs
> which one. Finding that out from the numbers is the job.

---

## 🚀 Quick start (5 minutes)

```bash
git clone <your classroom repo> && cd serve-the-traffic
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # just numpy (+ pytest)

python serve.py demo "Once upon a time"                # meet the model
python serve.py peek w1                                # look at the first ticket's traffic
python serve.py run --server naive --workload w1       # watch the inherited server struggle
```

You should see something like this:

```
  ┌─ w1_steady_chat · server: naive ─────────────────────────
  │ correctness    PASS   60/60 requests finished
  │ SLO met       █████░░░░░░░░░░░░░░░░░░░░░░░░░  16.7 %   (TTFT ≤ 2000 ms, no stall > 250 ms)
  │ throughput         105 tok/s
  │ TTFT          p50   14.2 s    p95   25.5 s
  │ TPOT          p50    117 ms   p95    141 ms
  │ worst stall   p95    154 ms   max    154 ms
  │ KV blocks     peak  274 / 512 referenced by running requests
  │ GPU           busy   99 %   memory-bound steps    0 %   steps 623
  │ tokens        prefill 1,249,795   decode 0
  └─ virtual time 46.4 s · wall 12.7 s
```

Half the users waited more than 14 seconds for their first word. Look at that report for a
while before you change anything. Two of those lines are already shouting at you.

---

## 🎫 Your ticket queue

Each ticket is one workload in `workloads/`. Its description is what the team that filed it
knows: the **symptom**, never the cause.

| Ticket | Workload | Filed by | What they say |
| :--- | :--- | :--- | :--- |
| **INC-101** | `w1_steady_chat` | Help desk | *"The bot takes forever to start answering. Traffic is totally normal today."* |
| **INC-102** | `w2_long_tail` | Writing assistant | *"Short questions sometimes take 20 seconds. Our users only asked for one sentence!"* |
| **INC-103** | `w3_big_context` | Summariser | *"The queue keeps growing. The GPU dashboard says memory is full, but these summaries are tiny."* |
| **INC-104** | `w4_shared_prompt` | Platform | *"We added our product instructions to every request and the server can't keep up anymore."* |
| **INC-105** | `w5_burst` | Storytelling app | *"Every time the batch team uploads documents, our users' live stories freeze."* |
| **INC-1??** | 🔒 *sealed* | ??? | Two more tickets arrive after you submit. They are run only by the grader. |

The sealed tickets look like real traffic from Bedtime Labs' customers, which you have already
read about above. A server tuned to pass five public traces will not pass them. A server whose
author understands *why* each fix works probably will.

Run `python serve.py peek <ticket>` to see the shape of the traffic: arrival times, prompt
lengths, the `max_tokens` clients ask for, the memory you have, the SLO, and a few decoded prompts.

---

## 🧠 How the system works

```mermaid
flowchart LR
    T[workload trace<br/>arrivals + prompts] -->|add_request| S
    subgraph yours [YOUR CODE]
      S[server/my_server.py<br/>scheduler · memory manager]
    end
    S -->|"engine.step(seqs)"| E
    subgraph given [THE GPU, do not edit]
      E[engine<br/>rules + KV pool] --> M[model<br/>tiny Llama, real math]
      E --> C[virtual clock<br/>Qwen3-0.6B on a T4]
    end
    E -->|tokens, finished| S
    E -->|every token, every timestamp| H[harness<br/>correctness check + metrics]
```

**The harness** replays a trace. When a request's arrival time comes, it calls
`server.add_request(req)`. Then it calls `server.step()` over and over.

**Your server** decides, every step, what the GPU does: which requests run, which of their tokens
are fed in, and where their keys and values live. It describes that as a list of `Seq` rows and
calls `engine.step(seqs)` **once**. That's the whole interface. Read
[`harness/api.py`](harness/api.py), it's short.

**The engine** owns the things you can't fake:

* **The KV pool.** A fixed number of physical blocks of 16 token slots each. Position `p` of a
  sequence lives in `block_table[p // 16]`, slot `p % 16`. There is no more memory than this.
* **The model.** Karpathy's [`stories260K`](https://huggingface.co/karpathy/tinyllamas), a real
  pretrained Llama (RoPE, RMSNorm, SwiGLU, 8 query heads sharing 4 KV heads). Tokens only come out
  of a real forward pass over the K/V *you* pointed it at. Point it at the wrong blocks and you get
  the wrong story.
* **The clock.** The tiny model is too small to have interesting timing, so every step is charged
  what it would cost to run **Qwen3-0.6B in fp16 on an NVIDIA T4**: the roofline from handbook
  chapter 2. Read [`harness/clock.py`](harness/clock.py). Every number in your report is in
  this virtual time, so your laptop's speed doesn't matter and everybody is graded on the same GPU.

### A step, concretely

```python
from harness.api import Seq

# request r7 has a 40-token prompt and has generated 3 tokens so far.
# Its K/V for positions 0..41 are already in blocks 12, 3 and 9.
# Feed the newest token (position 42) and ask for the next one:
seqs = [Seq("r7", tokens=[last_token], start_pos=42, block_table=[12, 3, 9], emit=True)]

# request r8 just arrived with a 300-token prompt. Prefill its first 128 tokens only:
seqs.append(Seq("r8", tokens=prompt[:128], start_pos=0, block_table=[20, 21, 22, 23, 24, 25, 26, 27], emit=False))

result = engine.step(seqs)
result.emitted["r7"]        # Emitted(token=287, finished=False)
result.duration             # 0.0112 virtual seconds
```

The engine also gives you `copy_blocks`, `swap_out`, `swap_in` and `drop_swapped`, all charged on
the clock. You may never need them. You may need them a lot. Read their docstrings.

---

## 📏 The rules

1. **Tokens must be exactly right.** Every generated token is checked against the reference,
   which is greedy decoding of the same model. One wrong token fails the workload. *(The model
   computes in float64 so that batching never flips a token: see "batch invariance" below.)*
2. **One `engine.step()` per `server.step()`.** One forward pass per scheduling decision.
3. **Stay inside the pool.** Block ids are `0 .. engine.num_blocks-1`. Two sequences may *read*
   the same block. Two sequences may not *write* the same slot in the same step.
4. **You don't know output lengths.** Like a real model hitting end-of-sequence, the engine
   tells you when a request is `finished`. You only know the client's `max_tokens` cap.
5. **Your server only sees what the harness gives it.** Reading `workloads/*.json` from your
   server, or editing anything under `harness/` or `model/`, is a zero. CI runs your
   `server/` against a fresh copy of everything else.
6. **AI tools: to learn, not to write.** Same as every level. In the oral you'll explain any line.

When you break a rule, the engine stops the run and tells you which rule and where:

```
  │ correctness    ERROR   41/250 requests finished
  │   rule broken at t=2.381s: requests w4-017 and w4-020 both write block 33 slot 6 in the same
  │   step. Two sequences are sharing a block that one of them is writing to.
```

---

## 🧪 The work loop

This is the part that's graded most heavily, so here it is spelled out:

```
 ┌──────────────────────────────────────────────────────────────────────────┐
 │  1. run      python serve.py run --server mine --workload w3 --log w3.csv │
 │  2. look     which metric is bad? by how much? what does the step log say?│
 │  3. guess    write the cause + a NUMBER you expect after the fix,         │
 │              in DIAGNOSIS.md, and commit it BEFORE you write the fix      │
 │  4. fix      change server/my_server.py                                   │
 │  5. measure  run again, compare with your prediction, explain the gap     │
 │  6. regress  python serve.py all --server mine  (did you break W1?)       │
 └──────────────────────────────────────────────────────────────────────────┘
```

Tools that help:

* `--log steps.csv` writes one row per engine step: time, rows, decode rows, prefill tokens, step
  duration, compute- or memory-bound, live blocks. Plot it. A frozen stream is very visible there.
* `python serve.py peek w5 -n 5` to read the traffic.
* `pytest` runs the harness self-tests and the quick checks in `tests/`. Add your own: an
  allocator you can't unit-test is an allocator you can't trust.
* The git history of your `DIAGNOSIS.md` is evidence. We look at commit times: a prediction
  committed *after* the fix is not a prediction.

---

## 📦 What you hand in

Push to your classroom repo when you're done, and tell us it's ready. CI runs `python serve.py all --server mine` on
every push, and the grader runs the sealed tickets. CI starts red: the server you inherit misses
four of the five tickets. It goes green once every public ticket passes.

| File | What |
| :--- | :--- |
| `server/my_server.py` (and any helpers in `server/`) | your server |
| `DIAGNOSIS.md` | one entry per ticket: symptom → hypothesis → **prediction** → change → result → gap. Template inside. |
| `DIAGNOSIS.md` §Calibration | **stretch:** compare `clock.py` with what you measured on a real T4 in A2 |
| `DIAGNOSIS.md` §Reflection | which ticket taught you most; which of your fixes would break on different traffic |

### Grading

| Part | Points |
| :--- | ---: |
| Correctness on every workload, public and sealed | **gate** (must pass) |
| `DIAGNOSIS.md`: right cause, prediction made first, gap explained honestly | **35** |
| Sealed tickets: SLO attainment and throughput, against the naive and reference servers | **30** |
| Public tickets: same | **15** |
| Calibration (clock vs your A2 T4 numbers) | **10** |
| Reflection | **10** |
| Oral, 15 min, once you're done | pass / redo |

A fast server with a wrong explanation scores below a slower one whose author knows exactly why
it's slow. The leaderboard (sealed-ticket score) is for bragging rights only.

### The oral, so there are no surprises

* "Open `DIAGNOSIS.md` at INC-103. Show me the number that told you what was wrong."
* "Which of your changes didn't help as much as you predicted? Why?"
* "Your virtual clock and the T4 disagreed. Which would you trust for a paper?"
* "Draw me a trace where your server does worse than the naive one."

---

## 📚 If you're stuck

Handbook chapters, in the order the tickets tend to need them:

| Feeling | Read |
| :--- | :--- |
| "every step costs the same as a prefill?" | Ch 1: generation and the KV cache |
| "why is this step memory-bound and that one compute-bound?" | Ch 2: inference arithmetic, roofline |
| "some requests wait for others to finish" | Ch 3: static vs continuous batching |
| "out of blocks, but the blocks are mostly empty" | Ch 3: paged KV, fragmentation |
| "the same tokens, over and over" | Ch 3: prefix sharing, ref-counts, copy-on-write |
| "everyone froze for half a second" | Ch 3: chunked prefill, per-step token budget |
| "out of memory mid-generation" | Ch 3: preemption, swap vs recompute |

And the papers behind all of it: [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180),
[Orca](https://www.usenix.org/conference/osdi22/presentation/yu),
[SGLang / RadixAttention](https://arxiv.org/abs/2312.07104),
[Sarathi-Serve](https://arxiv.org/abs/2403.02310).

---

## ❓ FAQ

<details><summary><b>Do I need a GPU?</b></summary>

No. Everything runs on a laptop CPU in seconds to a couple of minutes per workload. The GPU is
virtual (the clock). The only GPU work is the optional calibration stretch, which reuses your
A2 Colab numbers.
</details>

<details><summary><b>Why is the model so small? Is this realistic?</b></summary>

The model's job here is to make every token *checkable*, so you can't fake serving. The clock's
job is to make the *timing* realistic. Real serving systems are built and tuned the same way:
simulators with a roofline cost model, validated against hardware. The calibration stretch
asks you how far off ours is.
</details>

<details><summary><b>What's "batch invariance" and why float64?</b></summary>

With float32, the same token can get very slightly different logits depending on what else is
in the batch, because matrix multiplies add things up in a different order for different
shapes. Usually harmless, but when two tokens are nearly tied, greedy decoding can flip, and the
outputs diverge from there. It's a real problem in production (search "batch invariant
inference"). Float64 makes it vanishingly rare, so your scheduling decisions can never change
the text. The reference also records the handful of near-ties, and the checker forgives those.
</details>

<details><summary><b>My run says WRONG. Where do I even start?</b></summary>

The message names the first bad request and the position of the first wrong token. Something
fed the model the wrong K/V for an earlier position: a block that was freed and reused while
still in use, a block table that is off by one block, a shared block that someone wrote into,
or a sequence restarted from the wrong position. Re-run that workload with only the first few
requests while you debug (`--limit 20`), and write a unit test for your allocator.
</details>

<details><summary><b>The engine seems fast when I recompute things. Is recompute free?</b></summary>

In wall time, sometimes: the simulator remembers K/V it has already computed for identical
content, so that recomputing doesn't make *your laptop* crawl. On the virtual clock, never:
every token you feed is charged in full. Only the virtual clock is graded.
</details>

<details><summary><b>Can I change the block size, the pool size, or the step limits?</b></summary>

No: they're the GPU you were given. You can use less than all of it, if you can say why.
</details>

---

<div align="center">
<sub>
Model: <a href="https://github.com/karpathy/llama2.c">stories260K</a> by Andrej Karpathy (MIT), trained on TinyStories.
Cost model: Qwen3-0.6B config and NVIDIA T4 datasheet (see <code>harness/clock.py</code>).
Bedtime Labs is fictional. The incidents are not.
</sub>
</div>
