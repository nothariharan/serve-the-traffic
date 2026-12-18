# Diagnosis log

> **How this is graded (35 + 10 + 10 points).** We read this file and its git history. For each
> ticket we look for: the right cause, a numeric prediction **committed before the fix**, an honest
> comparison with what happened, and an explanation of the gap. Tag every number:
> `VIRTUAL` (from the harness / clock), `T4` (you measured it on a real GPU), `ANALYTIC` (from a
> formula), `PAPER` (quoted, with the source).
>
> Wrong guesses are fine and normal. Write them down too: a hypothesis you tested and rejected is
> evidence that you were reasoning, not pattern-matching.

Name:
Roll number:
Discussed with:

---

## Baseline: the naive server

Paste the scoreboard from `python serve.py all --server naive` here.

```

```

---

## INC-101 · `w1_steady_chat`

**Symptom.** Which metrics are bad, with numbers.

**Hypothesis.** What you think is causing it, and the evidence (a report line, a step-log plot, a
calculation).

**Prediction.** *Before changing anything:* what do you expect each key metric to become after
your fix, and why that number? Commit this section, then write the fix.

**Change.** What you changed in the server (a few lines, link the commit).

**Result.** The new numbers.

**Gap.** Prediction vs result. Why are they different? What did you learn about the system?

*(Repeat Hypothesis → Gap if your first idea was wrong. Keep the wrong ones.)*

---

## INC-102 · `w2_long_tail`

**Symptom.**

**Hypothesis.**

**Prediction.**

**Change.**

**Result.**

**Gap.**

---

## INC-103 · `w3_big_context`

**Symptom.**

**Hypothesis.**

**Prediction.**

**Change.**

**Result.**

**Gap.**

---

## INC-104 · `w4_shared_prompt`

**Symptom.**

**Hypothesis.**

**Prediction.**

**Change.**

**Result.**

**Gap.**

---

## INC-105 · `w5_burst`

**Symptom.**

**Hypothesis.**

**Prediction.**

**Change.**

**Result.**

**Gap.**

---

## Final scoreboard

Paste `python serve.py all --server mine`.

```

```

---

## Calibration (stretch, 10 points)

In A2 you measured TTFT and TPOT for Qwen3-0.6B on a Colab T4. `harness/clock.py` claims to
predict the same thing.

1. Use `harness.clock.step_cost` to predict TTFT for prompts of 128 to 4k tokens and TPOT for
   batch 1 to 32, for the same settings you measured. Put predicted and measured on one plot.
2. Where do they disagree, by how much, and why? (Think about what Hugging Face `generate()` does
   that a serving engine doesn't, and about the "effective" fractions in `clock.py`.)
3. If you could change one constant in `clock.py` to match your T4, which, and to what? Would that
   change any of your conclusions above?

---

## Reflection (10 points)

1. Which ticket taught you the most, and what was it?
2. Pick one of your fixes and describe traffic it would make *worse*. Why?
3. What is one thing the simulator can't capture that you'd expect to matter on a real GPU?
