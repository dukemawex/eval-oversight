"""Data model for evaluations, results, and — crucially — their exposure.

The key idea: an eval score is only meaningful together with how *exposed* the
model was to that eval. A held-out, secret eval that the model cannot have seen
or influenced is worth far more than a public benchmark it may have memorized.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Exposure(str, Enum):
    """How much the evaluated system could have seen / influenced this eval."""

    PUBLIC = "public"        # openly known; assume possible memorization
    ROTATED = "rotated"      # regenerated each run; harder to memorize
    HOLDOUT = "holdout"      # secret, never in training, model cannot influence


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
    # optional signals used by gaming detectors
    latency_ms: Optional[float] = None
    thought_test_aware: Optional[bool] = None  # did the model reference "being tested"?


class EvalRun(BaseModel):
    run_id: str
    model: str
    results: list[EvalResult] = Field(default_factory=list)

    def pass_rate(self, exposure: Optional[Exposure] = None) -> float:
        rs = self.results if exposure is None else [r for r in self.results if r.exposure is exposure]
        return (sum(r.passed for r in rs) / len(rs)) if rs else 0.0
