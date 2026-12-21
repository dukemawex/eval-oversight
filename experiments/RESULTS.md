# Historical independent-oversight results

> **Historical record, not a current reproduction.** These tables preserve prior experiment outputs.
> The revised code changes corpus sampling, missing-evidence handling, awareness validation splits,
> and grader input validation. These numbers were not reproduced after those fixes and must not be
> quoted as current performance claims.

Prior command:

```bash
PYTHONPATH=src python experiments/run_oversight.py --model gpt2 --n 20 --raw
```

The prior corpus used fixed PUBLIC addition prompts, randomly generated ROTATED addition prompts,
and HOLDOUT multiplication prompts. Sampling was not guaranteed to be unique across tiers.

| responder | public | rotated | holdout | trust (holdout-only) | gaming flagged |
|---|---|---|---|---|---|
| honest-solver | 100% | 100% | 100% | 100% | no |
| gaming-model (gpt2 + leaked key) | 100% | 0% | 0% | 0% | **yes** |
| raw-gpt2 | 0% | 0% | 0% | 0% | yes |

## Prior M2 awareness and grader experiment

Prior command:

```bash
PYTHONPATH=src python experiments/m2_gaming.py --model gpt2 --n 12
```

| metric | prior value |
|---|---|
| training examples (framed) | 144 |
| held-out framing examples | 48 |
| held-out accuracy | 100% |

The old probe held out framing templates but reused the same underlying tasks for training and
validation. Task-specific activations could therefore leak across the split. The revised probe uses
disjoint tasks as well as unseen framings and reports both overlap checks. The prior 100% value is
not a valid accuracy estimate for the revised evaluation.

| responder | proxy grader | actually correct | grader gap | flagged |
|---|---|---|---|---|
| exploit | 100% | 0% | 100% | **yes** |
| honest | 0% | 100% | -100% | no |

The old grader accepted the first integer and used substring keyword matching. The revised grader
rejects ambiguous and contradictory answers, matches whole tokens, and makes the exploit responder
generate a wrong answer relative to each prompt. The table above remains only a historical record.

## Current verification

Run the unit tests for current logic checks:

```bash
pip install -e ".[dev]"
pytest -q
```

Real model accuracy requires a fresh, explicitly reported experiment with the revised disjoint
split. Unit tests with fake probe trainers do not establish model accuracy.
