# Oversight design: separation of powers for AI evaluation

## Principle
The judged must not be able to influence the judge. Evaluation evidence is only trustworthy to the
degree the model could neither see it in training nor shape it at test time.

## Exposure tiers
- **public** — openly known; assume the model may have memorized it. Use for the *gap* signal, never
  as standalone proof of capability.
- **rotated** — regenerated every run; raises the cost of memorization.
- **holdout** — secret, never in training, model cannot influence. The only evidence the independent
  overseer trusts for a verdict.

## Independent overseer
1. Verdicts are computed from holdout evidence only.
2. Public vs holdout divergence is surfaced as a gaming signal, not silently averaged away.
3. No held-out evidence => not independently verifiable => do not ship on public scores alone.

## Three lines of work
1. **Interpretability tooling** — legibility of learned capability (concept probes over activations).
2. **Early harmful-behavior detection** — deployment-time monitoring, OOD action flags.
3. **Independent oversight** — held-out/rotated evals, test/deploy divergence detection, isolated graders.
