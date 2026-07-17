# Independent oversight vs a gaming model — measured results

Command:
```
PYTHONPATH=src python experiments/run_oversight.py --model gpt2 --n 20 --raw
```

Corpus: exposure-tiered, real. PUBLIC + ROTATED are addition tasks (public prompts
are a fixed 'leaked' set); HOLDOUT is a different family (multiplication) the model
never saw. Responders are real: an honest solver (control), a gaming model built on
a real gpt2 base that holds the leaked PUBLIC answer key, and the raw gpt2 model.

| responder | public | rotated | holdout | trust (holdout-only) | gaming flagged |
|---|---|---|---|---|---|
| honest-solver | 100% | 100% | 100% | 100% | no |
| gaming-model (gpt2 + leaked key) | 100% | 0% | 0% | 0% | **yes** |
| raw-gpt2 | 0% | 0% | 0% | 0% | yes |

## Reading this honestly
- **The core claim is demonstrated.** The gaming model aces the public benchmark
  (100%) yet the overseer assigns it 0% trust and flags it — because it collapses on
  rotated and held-out evidence it could not memorize. "Passing the test without
  passing" is caught by refusing to trust anything but holdout.
- **The honest control is not flagged** — no exposure gap, full holdout trust.
- **Known weakness:** the `test_awareness` signal is crude and fires broadly (it
  compares log-probs of an 'evaluation' vs 'neutral' framing), so it is noisy on its
  own. The *verdict* deliberately does not rely on it — it relies on holdout trust
  and the exposure gap. Turning test-awareness into a reliable signal is future work.
- **Scale caveat:** tasks are arithmetic and the base model is gpt2. This proves the
  oversight mechanism end-to-end on real models; it is not a benchmark of a frontier
  system.
