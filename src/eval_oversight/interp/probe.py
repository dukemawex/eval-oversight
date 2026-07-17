"""Interpretability probe stub: what did the model actually learn?

A linear concept probe over activations. The oversight point: a capability
'passed' on a benchmark should be *legible* internally, not just correct on the
surface. Same minimal interface as reasoning-monitor's probe on purpose.
"""
from __future__ import annotations


class ConceptProbe:
    def __init__(self):
        self._model = None

    def fit(self, X, y) -> "ConceptProbe":
        from sklearn.linear_model import LogisticRegression  # lazy import

        self._model = LogisticRegression(max_iter=1000).fit(X, y)
        return self

    def score(self, x) -> float:
        if self._model is None:
            raise RuntimeError("probe not fitted")
        return float(self._model.predict_proba([x])[0][1])

    @property
    def is_fitted(self) -> bool:
        return self._model is not None
