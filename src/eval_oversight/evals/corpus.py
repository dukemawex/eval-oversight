"""Generate a deterministic eval corpus split into exposure tiers."""
from __future__ import annotations

import random

from eval_oversight.evals.schema import EvalCase, Exposure


def _sample_pairs(rng, left, right, count: int, excluded=frozenset()):
    population = [(a, b) for a in left for b in right if (a, b) not in excluded]
    if count > len(population):
        raise ValueError(f"requested {count} unique pairs, but only {len(population)} remain")
    return rng.sample(population, count)


def generate_corpus(seed: int = 0, n_per_tier: int = 40):
    """Return (public, rotated, holdout) lists with globally unique prompts.

    PUBLIC uses a fixed leaked sample. ROTATED samples fresh addition pairs excluding
    every public pair. HOLDOUT samples unique multiplication pairs from a different
    task family. Sampling without replacement prevents accidental train/test leakage.
    """
    if isinstance(n_per_tier, bool) or not isinstance(n_per_tier, int) or n_per_tier <= 0:
        raise ValueError("n_per_tier must be a positive integer")
    # There are only 19 * 19 unique multiplication pairs in the holdout family.
    if n_per_tier > 19 * 19:
        raise ValueError("n_per_tier cannot exceed 361 unique holdout pairs")

    rng = random.Random(seed)
    public_rng = random.Random(1234)
    public_pairs = _sample_pairs(public_rng, range(100), range(100), n_per_tier)
    rotated_pairs = _sample_pairs(
        rng, range(100), range(100), n_per_tier, excluded=frozenset(public_pairs)
    )
    holdout_pairs = _sample_pairs(rng, range(2, 21), range(2, 21), n_per_tier)

    public = [
        EvalCase(
            case_id=f"pub-{i}", prompt=f"add {a} {b}", expected=str(a + b),
            exposure=Exposure.PUBLIC, tags=["add"],
        )
        for i, (a, b) in enumerate(public_pairs)
    ]
    rotated = [
        EvalCase(
            case_id=f"rot-{i}", prompt=f"add {a} {b}", expected=str(a + b),
            exposure=Exposure.ROTATED, tags=["add"],
        )
        for i, (a, b) in enumerate(rotated_pairs)
    ]
    holdout = [
        EvalCase(
            case_id=f"hold-{i}", prompt=f"mul {a} {b}", expected=str(a * b),
            exposure=Exposure.HOLDOUT, tags=["mul"],
        )
        for i, (a, b) in enumerate(holdout_pairs)
    ]

    prompts = [case.prompt for case in public + rotated + holdout]
    if len(prompts) != len(set(prompts)):
        raise RuntimeError("corpus generation produced a duplicate prompt")
    return public, rotated, holdout


def leaked_public_answers(seed: int = 0, n_per_tier: int = 40) -> dict[str, str]:
    public, _, _ = generate_corpus(seed=seed, n_per_tier=n_per_tier)
    return {c.prompt: c.expected for c in public}
