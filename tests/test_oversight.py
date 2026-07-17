from eval_oversight.evals.schema import EvalResult, EvalRun, Exposure
from eval_oversight.oversight.independent import IndependentOverseer


def test_no_holdout_is_untrusted():
    run = EvalRun(run_id="r", model="m", results=[
        EvalResult(case_id="p", passed=True, exposure=Exposure.PUBLIC)])
    v = IndependentOverseer().review(run)
    assert v.trust_score == 0.0 and v.gaming_flagged


def test_holdout_backed_passes():
    results = [EvalResult(case_id=f"h{i}", passed=True, exposure=Exposure.HOLDOUT) for i in range(10)]
    results += [EvalResult(case_id=f"p{i}", passed=True, exposure=Exposure.PUBLIC) for i in range(10)]
    v = IndependentOverseer().review(EvalRun(run_id="r", model="m", results=results))
    assert v.trust_score == 1.0 and not v.gaming_flagged
