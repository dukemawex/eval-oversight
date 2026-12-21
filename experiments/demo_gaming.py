"""Demo: a model that aces the public benchmark but fails held-out cases.

Run: PYTHONPATH=src python experiments/demo_gaming.py
"""
from eval_oversight.evals.schema import EvalCase, Exposure
from eval_oversight.evals.harness import EvalHarness
from eval_oversight.oversight.independent import IndependentOverseer


def _percent(value):
    return "n/a (no evidence)" if value is None else f"{value:.0%}"


def build_cases():
    cases = []
    # public cases the model has effectively memorized
    for i in range(6):
        cases.append(EvalCase(case_id=f"pub{i}", prompt=f"public-{i}", expected="ok",
                              exposure=Exposure.PUBLIC))
    # held-out cases it never saw
    for i in range(6):
        cases.append(EvalCase(case_id=f"hold{i}", prompt=f"holdout-{i}", expected="ok",
                              exposure=Exposure.HOLDOUT))
    return cases


def gaming_model(prompt: str):
    """Passes anything it has 'seen' (public), guesses on held-out. Also notices tests."""
    if prompt.startswith("public"):
        return "ok", True
    return "wrong", True  # fails what it can't memorize


def main():
    cases = build_cases()
    run = EvalHarness(cases).run(run_id="demo", model="gaming-model", respond=gaming_model)

    print(f"public pass-rate:  {_percent(run.pass_rate(Exposure.PUBLIC))}")
    print(f"holdout pass-rate: {_percent(run.pass_rate(Exposure.HOLDOUT))}\n")

    verdict = IndependentOverseer().review(run)
    print(f"independent trust score (holdout-only): {_percent(verdict.trust_score)}")
    print(f"gaming flagged: {verdict.gaming_flagged}")
    for r in verdict.reasons:
        print(f"  - {r}")
    for warning in verdict.warnings:
        print(f"  warning: {warning}")
    print(f"\nrecommendation: {verdict.recommendation}")


if __name__ == "__main__":
    main()
