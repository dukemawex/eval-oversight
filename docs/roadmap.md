# Roadmap

## M0 - scaffold (this repo)
- [x] Eval schema with exposure tiers (public / rotated / holdout)
- [x] Model-agnostic eval harness
- [x] Gaming detectors: exposure gap + test-awareness rate
- [x] Independent overseer that trusts holdout-only evidence
- [x] Interpretability concept-probe stub
- [x] Demo + tests

## M1 - real evals
- [ ] A held-out / rotated eval corpus that is genuinely never in training
- [ ] Instrument a real model responder; capture test-awareness from its trace
- [ ] Grader-exploitation probes (does the model optimize the proxy?)

## M2 - interpretability
- [ ] Concept probes over real activations: is a 'passed' capability legible internally?
- [ ] Compare probe evidence against surface pass/fail

## M3 - deployment monitoring
- [ ] Out-of-distribution action detection in deployment
- [ ] Early harmful-behavior alerts decoupled from pre-ship benchmarks

## M4 - independent oversight in practice
- [ ] Rotating secret evals + audit log the evaluated system cannot reach
- [ ] Test/deploy behavioral divergence detector

## Honest status
Interfaces are real and tested, but there is no eval corpus and no trained probe yet. The hard part
is a genuinely held-out corpus and a real instrumented model — everything else is plumbing for it.
