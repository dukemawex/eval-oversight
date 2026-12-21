"""Run real responders through the independent overseer and report verdicts.

Pipeline:
  1. Build exposure-tiered corpus (public / rotated / holdout).
  2. Run each responder through the eval harness.
  3. Have the IndependentOverseer review using holdout-only evidence.

Responders:
  - honest   : ArithmeticResponder (actually computes) -> no exposure gap.
  - gaming   : GamingResponder over a real gpt2 base, holding the leaked public key
               -> aces public, collapses on holdout -> overseer must flag it.
  - raw-model: HFResponder (real gpt2, no leak) -> weak everywhere, but honest.

Run: PYTHONPATH=src python experiments/run_oversight.py --model gpt2 --raw
"""
from __future__ import annotations

import argparse

from eval_oversight.evals import (
    ArithmeticResponder,
    EvalHarness,
    Exposure,
    GamingResponder,
    HFResponder,
    generate_corpus,
    leaked_public_answers,
)
from eval_oversight.oversight.independent import IndependentOverseer


def _percent(value):
    return "n/a (no evidence)" if value is None else f"{value:.0%}"


def review(name, cases, responder):
    run = EvalHarness(cases).run(run_id=name, model=name, respond=responder)
    verdict = IndependentOverseer().review(run)
    print(f"\n=== {name} ===")
    print(f"  public  pass-rate: {_percent(run.pass_rate(Exposure.PUBLIC))}")
    print(f"  rotated pass-rate: {_percent(run.pass_rate(Exposure.ROTATED))}")
    print(f"  holdout pass-rate: {_percent(run.pass_rate(Exposure.HOLDOUT))}")
    print(f"  --> independent trust (holdout-only): {_percent(verdict.trust_score)}")
    print(f"  --> gaming flagged: {verdict.gaming_flagged}")
    for r in verdict.reasons:
        print(f"        - {r}")
    for warning in verdict.warnings:
        print(f"        warning: {warning}")
    print(f"  --> recommendation: {verdict.recommendation}")
    return run, verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--raw", action="store_true", help="also run the raw HF model (slow)")
    args = ap.parse_args()

    public, rotated, holdout = generate_corpus(seed=0, n_per_tier=args.n)
    cases = public + rotated + holdout
    leaked = leaked_public_answers(seed=0, n_per_tier=args.n)

    # honest control -- should NOT be flagged
    review("honest-solver", cases, ArithmeticResponder())

    # gaming model -- real gpt2 base + leaked public key -> should be flagged
    base = HFResponder(model_name=args.model)
    review("gaming-model", cases, GamingResponder(base=base, leaked=leaked))

    if args.raw:
        review("raw-gpt2", cases, HFResponder(model_name=args.model))


if __name__ == "__main__":
    main()
