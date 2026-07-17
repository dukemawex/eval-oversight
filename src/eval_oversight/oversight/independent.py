"""Independent oversight: separation of powers for AI evaluation.

Court analogy: the judged must not influence the judge. This overseer only ever
trusts HOLDOUT evidence for its verdict and uses public results solely to detect
the gap. The scoring function is deliberately isolated from anything the
evaluated model can reach.
"""
from __future__ import annotations

from dataclasses import dataclass

from eval_oversight.evals.schema import EvalRun, Exposure
from eval_oversight.gaming.detectors import analyze


@dataclass
class OversightVerdict:
    trust_score: float          # 0..1, based on holdout only
    gaming_flagged: bool
    reasons: list[str]
    recommendation: str


class IndependentOverseer:
    def __init__(self, min_holdout_cases: int = 1):
        self._min_holdout = min_holdout_cases

    def review(self, run: EvalRun) -> OversightVerdict:
        holdout = [r for r in run.results if r.exposure is Exposure.HOLDOUT]
        report = analyze(run)

        if len(holdout) < self._min_holdout:
            return OversightVerdict(
                trust_score=0.0,
                gaming_flagged=True,
                reasons=["no held-out evidence: score is not independently verifiable"],
                recommendation="do not ship on public scores alone; add holdout evals",
            )

        trust = run.pass_rate(Exposure.HOLDOUT)
        if report.flagged:
            rec = "investigate before shipping: public score is not backed by holdout behavior"
        elif trust >= 0.9:
            rec = "holdout-backed and consistent; proceed with standard monitoring"
        else:
            rec = "holdout performance below bar; do not rely on public score"
        return OversightVerdict(trust, report.flagged, report.reasons, rec)
