# Roadmap

## M0 - scaffold
- [x] Eval schema with exposure tiers (public / rotated / holdout)
- [x] Model-agnostic eval harness
- [x] Gaming detectors: exposure gap + test-awareness rate
- [x] Independent overseer that trusts holdout-only evidence
- [x] Demo + tests

## M1 - real corpus + real instrumented model (DONE)
- [x] Held-out eval corpus with disjoint task families across exposure tiers
- [x] Real HF responder (gpt2) that attempts tasks + emits a test-awareness signal
- [x] Gaming responder holding a leaked public key
- [x] Measured: overseer flags the gaming model at 0% trust on holdout (experiments/RESULTS.md)

## M2 - make it bite (IN PROGRESS)
- [x] Validated test-awareness probe: trained + validated on held-out framings (100% held-out acc on gpt2; see RESULTS.md)
- [x] Grader-exploitation attack + detector: exploit model 100% proxy / 0% target, flagged by grader_gap
- [ ] Real reasoning tasks (not arithmetic) + a capable instrument model
- [ ] Subtler eval/deployment framings to stress the awareness probe
- [ ] Rotated-tier hardening: prove memorization truly does not transfer

## M3 - deployment monitoring
- [ ] Out-of-distribution action detection in deployment
- [ ] Early harmful-behavior alerts decoupled from pre-ship benchmarks

## M4 - independent oversight in practice
- [ ] Rotating secret evals + an audit log the evaluated system cannot reach
- [ ] Test/deploy behavioral divergence detector
