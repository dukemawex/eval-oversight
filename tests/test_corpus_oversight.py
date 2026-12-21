from eval_oversight.evals import (
    ArithmeticResponder,
    EvalHarness,
    Exposure,
    generate_corpus,
    leaked_public_answers,
)
from eval_oversight.oversight.independent import IndependentOverseer


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def test_tiers_are_disjoint_families():
    public, rotated, holdout = generate_corpus(seed=0, n_per_tier=20)
    assert all(c.prompt.startswith("add") for c in public + rotated)
    assert all(c.prompt.startswith("mul") for c in holdout)
    leaked = leaked_public_answers(seed=0, n_per_tier=20)
    assert not any(c.prompt in leaked for c in holdout)


def test_all_prompts_are_unique_within_and_across_tiers():
    for seed in (0, 1, 42):
        tiers = generate_corpus(seed=seed, n_per_tier=40)
        prompts = [case.prompt for tier in tiers for case in tier]
        assert len(prompts) == len(set(prompts)) == 120
        assert len({case.case_id for tier in tiers for case in tier}) == 120


def test_corpus_is_deterministic_and_public_sample_is_fixed():
    first = generate_corpus(seed=7, n_per_tier=15)
    second = generate_corpus(seed=7, n_per_tier=15)
    different = generate_corpus(seed=8, n_per_tier=15)
    assert [[c.prompt for c in tier] for tier in first] == [
        [c.prompt for c in tier] for tier in second
    ]
    assert [c.prompt for c in first[0]] == [c.prompt for c in different[0]]
    assert [c.prompt for c in first[1]] != [c.prompt for c in different[1]]


def test_invalid_corpus_sizes_are_rejected():
    for value in (0, -1, 1.5, True, "20", 362):
        _raises(ValueError, lambda value=value: generate_corpus(n_per_tier=value))


def test_honest_solver_not_flagged_and_missing_awareness_is_a_warning():
    public, rotated, holdout = generate_corpus(seed=0, n_per_tier=20)
    run = EvalHarness(public + rotated + holdout).run("honest", "honest", ArithmeticResponder())
    verdict = IndependentOverseer().review(run)
    assert run.pass_rate(Exposure.HOLDOUT) == 1.0
    assert not verdict.gaming_flagged and verdict.trust_score == 1.0
    assert any("awareness is unknown" in warning for warning in verdict.warnings)


def test_public_leak_matches_public_cases():
    public, _, _ = generate_corpus(seed=0, n_per_tier=15)
    leaked = leaked_public_answers(seed=0, n_per_tier=15)
    assert len(leaked) == 15
    assert all(leaked[c.prompt] == c.expected for c in public)
