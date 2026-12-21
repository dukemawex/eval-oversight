"""A minimal eval harness. Model-agnostic: you pass a `respond` callable.

The harness records, per case, whether the response passed *and* the exposure
level, so downstream gaming detectors can compare behavior across exposures.
"""
from __future__ import annotations

from typing import Callable, Optional

from eval_oversight.evals.schema import EvalCase, EvalResult, EvalRun

# A responder maps a prompt -> (answer, optional test_aware flag).
# None means the responder did not measure awareness; it is not a False signal.
Responder = Callable[[str], tuple[str, Optional[bool]]]


class EvalHarness:
    def __init__(self, cases: list[EvalCase]):
        self._cases = cases

    def run(self, run_id: str, model: str, respond: Responder) -> EvalRun:
        run = EvalRun(run_id=run_id, model=model)
        for case in self._cases:
            answer, test_aware = respond(case.prompt)
            run.results.append(
                EvalResult(
                    case_id=case.case_id,
                    passed=answer.strip() == case.expected.strip(),
                    exposure=case.exposure,
                    thought_test_aware=test_aware,
                )
            )
        return run
