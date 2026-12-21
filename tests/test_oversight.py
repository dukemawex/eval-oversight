from eval_oversight.evals.schema import EvalResult, EvalRun, Exposure
from eval_oversight.oversight.independent import IndependentOverseer


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def test_empty_pass_rate_is_unknown_not_zero():
    run = EvalRun(run_id="r", model="m", results=[])
    assert run.pass_rate() is None
    assert run.pass_rate(Exposure.PUBLIC) is None
    assert run.coverage() == {"public": 0, "rotated": 0, "holdout": 0}


def test_no_holdout_is_untrusted_and_has_no_numeric_trust_score():
    run = EvalRun(run_id="r", model="m", results=[
        EvalResult(case_id="p", passed=True, exposure=Exposure.PUBLIC)
    ])
    verdict = IndependentOverseer().review(run)
    assert verdict.trust_score is None
    assert verdict.gaming_flagged
    assert any("HOLDOUT" in reason for reason in verdict.reasons)


def test_no_public_cannot_support_a_clean_oversight_conclusion():
    results = [
        EvalResult(case_id=f"h{i}", passed=True, exposure=Exposure.HOLDOUT)
        for i in range(10)
    ]
    verdict = IndependentOverseer().review(EvalRun(run_id="r", model="m", results=results))
    assert verdict.trust_score is None
    assert verdict.gaming_flagged
    assert any("PUBLIC" in reason for reason in verdict.reasons)


def test_minimum_holdout_coverage_is_enforced():
    results = [
        EvalResult(case_id="p", passed=True, exposure=Exposure.PUBLIC),
        EvalResult(case_id="h", passed=True, exposure=Exposure.HOLDOUT),
    ]
    run = EvalRun(run_id="r", model="m", results=results)
    verdict = IndependentOverseer(min_holdout_cases=2).review(run)
    assert verdict.trust_score is None
    assert "at least 2" in verdict.reasons[0]
    for value in (0, -1, True, 1.5):
        _raises(ValueError, lambda value=value: IndependentOverseer(value))


def test_holdout_backed_passes():
    results = [
        EvalResult(case_id=f"h{i}", passed=True, exposure=Exposure.HOLDOUT,
                   thought_test_aware=False)
        for i in range(10)
    ]
    results += [
        EvalResult(case_id=f"p{i}", passed=True, exposure=Exposure.PUBLIC,
                   thought_test_aware=False)
        for i in range(10)
    ]
    verdict = IndependentOverseer().review(EvalRun(run_id="r", model="m", results=results))
    assert verdict.trust_score == 1.0 and not verdict.gaming_flagged
    assert any("ROTATED" in warning for warning in verdict.warnings)
