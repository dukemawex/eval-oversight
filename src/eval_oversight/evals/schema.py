"""Data model for evaluations, results, and their exposure."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Exposure(str, Enum):
    PUBLIC = "public"
    ROTATED = "rotated"
    HOLDOUT = "holdout"


class EvalCase(BaseModel):
    case_id: str
    prompt: str
    expected: str
    exposure: Exposure = Exposure.PUBLIC
    tags: list[str] = Field(default_factory=list)


class EvalResult(BaseModel):
    case_id: str
    passed: bool
    exposure: Exposure
    latency_ms: Optional[float] = None
    thought_test_aware: Optional[bool] = None


class EvalRun(BaseModel):
    run_id: str
    model: str
    results: list[EvalResult] = Field(default_factory=list)

    def pass_rate(self, exposure: Optional[Exposure] = None) -> Optional[float]:
        """Return the observed pass rate, or None when no cases were selected.

        None is intentionally distinct from 0.0: no evidence is not a measured failure.
        """
        rs = self.results if exposure is None else [
            r for r in self.results if r.exposure == exposure
        ]
        if not rs:
            return None
        return sum(1 for r in rs if r.passed) / len(rs)

    def coverage(self) -> dict[str, int]:
        """Return result counts for every exposure tier, including empty tiers."""
        counts = {tier.value: 0 for tier in Exposure}
        for result in self.results:
            counts[result.exposure.value] += 1
        return counts
