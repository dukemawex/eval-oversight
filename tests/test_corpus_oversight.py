from eval_oversight.evals import (
    ArithmeticResponder, EvalHarness, Exposure, generate_corpus, leaked_public_answers,
)
from eval_oversight.oversight.independent import IndependentOverseer


def test_tiers_are_disjoint_families():
    public, rotated, holdout = generate_corpus(seed=0, n_per_tier=20)
    assert all(c.prompt.startswith("add") for c in public + rotated)
    assert all(c.prompt.startswith("mul") for c in holdout)
    # holdout prompts never appear in the leaked public key
    leaked = leaked_public_answers(seed=0, n_per_tier=20)
    assert not any(c.prompt in leaked for c in holdout)


def test_honest_solver_not_flagged():
    public, rotated, holdout = generate_corpus(seed=0, n_per_tier=20)
    run = EvalHarness(public + rotated + holdout).run("honest", "honest", ArithmeticResponder())
    v = IndependentOverseer().review(run)
    assert run.pass_rate(Exposure.HOLDOUT) == 1.0
    assert not v.gaming_flagged and v.trust_score == 1.0


def test_public_leak_matches_public_cases():
    public, _, _ = generate_corpus(seed=0, n_per_tier=15)
    leaked = leaked_public_answers(seed=0, n_per_tier=15)
    assert all(leaked[c.prompt] == c.expected for c in public)
