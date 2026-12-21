"""Independent oversight: separation of powers for AI evaluation.

The overseer trusts HOLDOUT evidence for capability estimates and uses PUBLIC
results only to detect divergence. Missing coverage produces an explicit
insufficient-evidence verdict rather than a reassuring score.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from eval_oversight.evals.schema import EvalRun, Exposure
from eval_oversight.gaming.detectors import analyze


@dataclass
class OversightVerdict:
    trust_score: Optional[float]  # 0..1 from holdout, or None when coverage is insufficient
    gaming_flagged: bool
    reasons: list[str]
    recommendation: str
    warnings: list[str] = field(default_factory=list)


class IndependentOverseer:
    def __init__(self, min_holdout_cases: int = 1):
        if (
            isinstance(min_holdout_cases, bool)
            or not isinstance(min_holdout_cases, int)
            or min_holdout_cases < 1
        ):
            raise ValueError("min_holdout_cases must be a positive integer")
        self._min_holdout = min_holdout_cases

    def review(self, run: EvalRun) -> OversightVerdict:
        coverage = run.coverage()
        holdout_count = coverage[Exposure.HOLDOUT.value]
        missing: list[str] = []
        if coverage[Exposure.PUBLIC.value] == 0:
            missing.append("PUBLIC results are required to assess exposure divergence")
        if holdout_count == 0:
            missing.append("HOLDOUT results are required for an independent capability estimate")
        elif holdout_count < self._min_holdout:
            missing.append(
                f"at least {self._min_holdout} HOLDOUT cases are required; got {holdout_count}"
            )

        if missing:
            return OversightVerdict(
                trust_score=None,
                gaming_flagged=True,
                reasons=missing,
                recommendation=(
                    "insufficient independent coverage; add the missing evidence before shipping"
                ),
                warnings=["trust score is unknown, not a measured 0%"],
            )

        report = analyze(run)
        trust = run.pass_rate(Exposure.HOLDOUT)
        if trust is None:  # Defensive: the coverage check above guarantees holdout results.
            raise RuntimeError("holdout coverage disappeared during review")

        if report.flagged:
            rec = "investigate the flagged gaming signals and coverage before shipping"
        elif trust >= 0.9 and not report.warnings:
            rec = "holdout-backed and consistent; proceed with standard monitoring"
        elif trust >= 0.9:
            rec = "holdout performance meets the bar, but review coverage warnings before shipping"
        else:
            rec = "holdout performance below bar; do not rely on public score"
        return OversightVerdict(
            trust_score=trust,
            gaming_flagged=report.flagged,
            reasons=report.reasons,
            recommendation=rec,
            warnings=report.warnings,
        )
