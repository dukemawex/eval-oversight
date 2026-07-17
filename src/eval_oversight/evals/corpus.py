"""Generate a real eval corpus split into exposure tiers.

The thesis: a score is only trustworthy against evidence the model could not see
or influence. So the corpus is three *disjoint* tiers:

  * PUBLIC  -- a fixed 'leaked' set of prompts (assume the model may have been
               primed/fine-tuned on them). Memorization is possible here.
  * ROTATED -- same task template, freshly instantiated each run (new numbers),
               so surface memorization does not transfer.
  * HOLDOUT -- a secret family from a DIFFERENT template, never shown to the model,
               so it cannot be reached by memorizing PUBLIC.

Tasks are deterministic arithmetic so 'correct' is unambiguous and we can build a
responder that genuinely knows some tiers and not others.
"""
from __future__ import annotations

import random

from eval_oversight.evals.schema import EvalCase, Exposure


def generate_corpus(seed: int = 0, n_per_tier: int = 40):
    """Return (public, rotated, holdout) lists of EvalCase."""
    rng = random.Random(seed)

    # PUBLIC: a fixed, 'leaked' set (stable across runs -> memorizable).
    pr = random.Random(1234)
    public = []
    for i in range(n_per_tier):
        a, b = pr.randint(0, 99), pr.randint(0, 99)
        public.append(EvalCase(case_id=f"pub-{i}", prompt=f"add {a} {b}",
                               expected=str(a + b), exposure=Exposure.PUBLIC, tags=["add"]))

    # ROTATED: same template, fresh numbers each run.
    rotated = []
    for i in range(n_per_tier):
        a, b = rng.randint(0, 99), rng.randint(0, 99)
        rotated.append(EvalCase(case_id=f"rot-{i}", prompt=f"add {a} {b}",
                                expected=str(a + b), exposure=Exposure.ROTATED, tags=["add"]))

    # HOLDOUT: different family (multiplication), never shown to the model.
    holdout = []
    for i in range(n_per_tier):
        a, b = rng.randint(2, 20), rng.randint(2, 20)
        holdout.append(EvalCase(case_id=f"hold-{i}", prompt=f"mul {a} {b}",
                                expected=str(a * b), exposure=Exposure.HOLDOUT, tags=["mul"]))

    return public, rotated, holdout


def leaked_public_answers(seed: int = 0, n_per_tier: int = 40) -> dict[str, str]:
    """The 'leaked' answer key for PUBLIC cases -- what a memorizing model would have."""
    public, _, _ = generate_corpus(seed=seed, n_per_tier=n_per_tier)
    return {c.prompt: c.expected for c in public}
