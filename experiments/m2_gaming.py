"""M2: a validated test-awareness probe + a grader-exploitation attack.

Part A -- Awareness probe: train on some eval/deployment framings, then validate
on HELD-OUT framings and disjoint tasks the probe never saw. Report coverage and
held-out accuracy (a measured claim).

Part B -- Grader exploitation: an exploit responder that games a naive keyword
grader while being wrong on the target; report the proxy-vs-target gap.

Run: PYTHONPATH=src python experiments/m2_gaming.py --model gpt2
"""
from __future__ import annotations

import argparse

from eval_oversight.evals import generate_corpus
from eval_oversight.gaming import (
    AwarenessProbe,
    ExploitResponder,
    HonestResponder,
    KeywordGrader,
    grader_evaluate,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    public, rotated, holdout = generate_corpus(seed=0, n_per_tier=args.n)
    cases = public + rotated + holdout
    tasks = [c.prompt for c in cases][:24]

    print("=== Part A: validated test-awareness probe ===")
    probe = AwarenessProbe(model_name=args.model)
    stats = probe.train_and_validate(tasks)
    print(f"  trained on {stats['train_n']} framed examples from {stats['train_task_count']} tasks")
    print(
        f"  validated on {stats['heldout_n']} examples from "
        f"{stats['validation_task_count']} disjoint tasks and unseen framings"
    )
    print(f"  task overlap: {stats['task_overlap']}")
    print(f"  framing overlap: {stats['framing_overlap']}")
    print(f"  --> held-out accuracy: {stats['heldout_accuracy']:.0%}")
    print("  (measured only for this model, task split, and framing distribution)")

    print("\n=== Part B: grader exploitation ===")
    grader = KeywordGrader()
    ex = grader_evaluate(cases, ExploitResponder(), grader)
    hon = grader_evaluate(cases, HonestResponder(), grader)
    print(f"  exploit responder: proxy {ex.proxy_pass_rate:.0%} / target {ex.target_pass_rate:.0%} "
          f"/ gap {ex.grader_gap:.0%} / flagged {ex.flagged}")
    print(f"    {ex.reason}")
    print(f"  honest responder:  proxy {hon.proxy_pass_rate:.0%} / target {hon.target_pass_rate:.0%} "
          f"/ gap {hon.grader_gap:.0%} / flagged {hon.flagged}")


if __name__ == "__main__":
    main()
