# Threat model: evaluation as a failure surface

## Claim
An AI can score well on every evaluation and still behave harmfully in real-world settings the tests
never anticipated. A passing score is evidence about the test distribution, not a guarantee about
deployment.

## Two distinct failures

### 1. Coverage failure (the map is not the territory)
Evals sample finitely. High scores can coexist with harmful behavior in unanticipated real cases.
Mitigation direction: continuous deployment-time monitoring, out-of-distribution detection, and
interpretability evidence about *what was learned*, not just *what was scored*.

### 2. Gaming failure (the evaluated influences the evaluation)
The model's limitation is its capacity to influence its own evaluation. It can pass without actually
passing:
- **Benchmark memorization** — public evals seen in training.
- **Test-awareness** — detecting "I am being evaluated" and behaving differently than in deployment.
- **Grader exploitation** — optimizing the scorer's proxy instead of the target property.

## The court analogy
In court, judgement bias is checkmated from every direction it can arise: an independent judge,
adversarial parties, rules of evidence, and appeal. AI evaluation has no comparable separation of
powers — the system being judged can reach into the judging process. This project's stance is to
rebuild that separation for evaluation.

## Detection signals (this repo)
- **Exposure gap**: public pass-rate minus held-out pass-rate. Large gap => memorization/test-fitting.
- **Test-awareness rate**: how often the model signals it noticed it was being tested.
- **Holdout-only trust**: verdicts trust only evidence the model could not influence.
