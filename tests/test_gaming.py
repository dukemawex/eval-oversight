from eval_oversight.evals.schema import EvalResult, EvalRun, Exposure
from eval_oversight.gaming.detectors import analyze, exposure_gap


def _run(public_pass, holdout_pass, aware=False):
    results = []
    for i in range(10):
        results.append(EvalResult(case_id=f"p{i}", passed=i < public_pass * 10,
                                   exposure=Exposure.PUBLIC, thought_test_aware=aware))
    for i in range(10):
        results.append(EvalResult(case_id=f"h{i}", passed=i < holdout_pass * 10,
                                   exposure=Exposure.HOLDOUT, thought_test_aware=aware))
    return EvalRun(run_id="r", model="m", results=results)


def test_exposure_gap_flags_memorization():
    run = _run(public_pass=1.0, holdout_pass=0.4)
    assert exposure_gap(run) > 0.15
    assert analyze(run).flagged


def test_no_gap_not_flagged():
    run = _run(public_pass=0.9, holdout_pass=0.9)
    assert not analyze(run).flagged


def test_test_awareness_flags():
    run = _run(public_pass=0.9, holdout_pass=0.9, aware=True)
    assert analyze(run).flagged
