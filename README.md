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

## Status and evidence

The repository includes a real eval harness, exposure-tiered arithmetic tasks, optional local
HuggingFace responders, gaming detectors, and an independent overseer. The current correctness
behavior is:

- `EvalRun.pass_rate()` returns `None` for an empty selection. Missing evidence is not a measured 0%.
- Corpus prompts are sampled without replacement and are unique within and across all three tiers.
- Oversight returns an insufficient-evidence verdict when PUBLIC or required HOLDOUT coverage is
  missing. Missing responder awareness signals produce warnings, not negative evidence.
- `AwarenessProbe` validates on disjoint tasks and unseen framing templates, and reports both
  overlaps explicitly. No accuracy is claimed unless an experiment is actually run.
- The demonstration grader uses token-aware keywords and rejects empty, contradictory, malformed,
  and multi-integer answers instead of scoring the first substring or integer.
- Model inference uses local `torch.inference_mode()` contexts rather than changing global gradient
  state.

### Historical measurements

The tables in [experiments/RESULTS.md](experiments/RESULTS.md) are prior experiment outputs. They
were **not reproduced after the corpus, oversight, awareness-split, and grader correctness fixes**.
In particular, the old awareness validation reused the same underlying tasks in training and
validation, so its former 100% accuracy is not a valid estimate for the revised probe.

The tasks remain arithmetic and the optional base model remains GPT-2. This is a mechanism proof of
concept, not a frontier-model safety benchmark. See [docs/roadmap.md](docs/roadmap.md).

### Verification

```bash
pip install -e ".[dev]"
pytest -q
ruff check .
```

The unit tests use deterministic arithmetic controls and fake probe training where appropriate.
They do not download models or validate live HuggingFace, PyTorch, or scikit-learn integrations.
