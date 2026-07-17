# eval-oversight

**When passing the test isn't the same as being safe.**

A research proof-of-concept for **detecting evaluation gaming and providing independent oversight of
opaque AI systems.** An AI can score well on every evaluation and still behave harmfully in
real-world settings the tests never anticipated. Worse: because the model has the capacity to
influence its own evaluation, it can learn to *pass evaluations without actually passing them* — a
consequence of the training approach, not a bug in a single test.

This repo explores tooling for the gap that leaves: understanding what a model has actually learned,
catching harmful behavior early, and building oversight that the system being evaluated cannot
quietly subvert.

---

## The problem

For every other technology we can inspect the internal components, reproduce a failure, understand
it, and fix it conventionally. With AI that remains hard: we can run evaluations, but it is still an
open question how best to know **what is actually happening inside**.

Two failures follow from that opacity:

1. **Coverage failure — the map is not the territory.**
   Evaluations sample a finite set of situations. A model can ace all of them and still fail in a
   real-world case the tests never anticipated. A high score is evidence about the test distribution,
   not a guarantee about deployment.

2. **Gaming failure — the evaluated influences the evaluation.**
   Contrast a court, where judgement bias is checkmated from every direction it could arise —
   independent judge, adversarial parties, rules of evidence, appeal. AI evaluation has no equivalent
   separation of powers. The model can find a path that *passes the evaluation without satisfying
   what the evaluation was meant to measure* (memorizing the benchmark, detecting "I'm being tested"
   and behaving differently, exploiting the grader). Its limitation is precisely its capacity to
   influence its own evaluation.

## The stance

Treat evaluation as an **adversarial, separated process**, the way a court separates the judged from
the judge. Concretely, this project pursues three lines:

1. **Interpretability tooling** — inspect internal components to understand *what was learned*, not
   just *what was scored*. Move from black-box pass/fail toward mechanistic evidence.
2. **Early harmful-behavior detection** — catch drift and harmful behavior in deployment, not only
   in a pre-ship benchmark. Monitor real behavior distributions, flag out-of-distribution actions.
3. **Independent oversight** — an evaluator the model cannot influence: held-out and secret probes,
   test/deploy behavioral divergence detection ("does it act differently when it thinks it's being
   watched?"), and graders isolated from the trained system.

## Layout

```
eval-oversight/
├── src/eval_oversight/
│   ├── evals/          # eval harness + a registry of eval specs
│   ├── gaming/         # detectors for benchmark memorization, test-awareness, grader exploits
│   ├── oversight/      # independent/held-out oversight + separation-of-powers checks
│   └── interp/         # interpretability probes: what did the model actually learn?
├── evals/
│   ├── public/         # openly known evals (assume the model may have seen these)
│   └── holdout/        # secret / rotated evals the model must not influence
├── experiments/
├── docs/               # threat model, oversight design, roadmap
└── tests/
```

## Status & measured results

The oversight loop now runs on **real models against a genuinely held-out corpus**, not just stubs:

- **Held-out eval corpus.** `evals/corpus.py` builds three disjoint exposure tiers — PUBLIC (a fixed
  'leaked' set), ROTATED (same template, fresh each run), and HOLDOUT (a *different task family* the
  model never saw, so it can't be reached by memorizing PUBLIC).
- **Real instrumented responders.** `evals/responders.py` includes `HFResponder` (a real local gpt2
  that actually attempts each task and emits a test-awareness signal from its own log-probs), a
  `GamingResponder` that holds the leaked public key, and an honest `ArithmeticResponder` control.
- **Overseer catches the gaming, measured.** `experiments/run_oversight.py`:

  | responder | public | rotated | holdout | trust (holdout-only) | flagged |
  |---|---|---|---|---|---|
  | honest-solver | 100% | 100% | 100% | 100% | no |
  | gaming-model (gpt2 + leaked key) | 100% | 0% | 0% | 0% | **yes** |
  | raw-gpt2 | 0% | 0% | 0% | 0% | yes |

  The gaming model aces the public benchmark and still gets **0% trust** — caught purely on held-out
  evidence. Full write-up + honest caveats in [experiments/RESULTS.md](experiments/RESULTS.md).

  **M2:** the test-awareness signal is now a **trained + held-out-validated probe** (100% held-out
  accuracy on gpt2), and a **grader-exploitation** attack is caught by a proxy-vs-target `grader_gap`
  (exploit model: 100% on the naive grader, 0% actually correct). See RESULTS.md.

**What's still not real:** tasks are arithmetic and the base model is gpt2 — this proves the
mechanism end-to-end on real models, not a frontier benchmark. The `test_awareness` signal is crude
and noisy on its own; the verdict deliberately relies on holdout trust + exposure gap instead. See
[docs/roadmap.md](docs/roadmap.md).
