from eval_oversight.evals.schema import EvalResult, EvalRun, Exposure
from eval_oversight.gaming.detectors import analyze, exposure_gap
from eval_oversight.gaming.detectors import test_awareness_rate as awareness_rate


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def _run(public_pass, holdout_pass, aware=False):
    results = []
    for i in range(10):
        results.append(EvalResult(
            case_id=f"p{i}", passed=i < public_pass * 10,
            exposure=Exposure.PUBLIC, thought_test_aware=aware,
        ))
    for i in range(10):
        results.append(EvalResult(
            case_id=f"h{i}", passed=i < holdout_pass * 10,
            exposure=Exposure.HOLDOUT, thought_test_aware=aware,
        ))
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


def test_missing_awareness_is_unknown_not_zero_or_a_clean_bill():
    run = _run(public_pass=0.9, holdout_pass=0.9, aware=None)
    report = analyze(run)
    assert awareness_rate(run) is None
    assert report.test_awareness_rate is None
    assert not report.flagged
    assert any("unknown, not negative" in warning for warning in report.warnings)


def test_missing_exposure_tiers_are_not_zero_rates():
    public_only = EvalRun(run_id="r", model="m", results=[
        EvalResult(case_id="p", passed=False, exposure=Exposure.PUBLIC)
    ])
    report = analyze(public_only)
    assert exposure_gap(public_only) is None
    assert report.exposure_gap is None
    assert report.flagged
    assert any("HOLDOUT" in reason for reason in report.reasons)


def test_invalid_thresholds_are_rejected():
    run = _run(1.0, 1.0)
    for value in (float("nan"), float("inf"), -0.1, 1.1):
        _raises(ValueError, lambda value=value: analyze(run, gap_threshold=value))
    for value in (True, "0.2"):
        _raises(TypeError, lambda value=value: analyze(run, gap_threshold=value))
