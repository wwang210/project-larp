# Reproducible baseline — 2026-08-19/22, seeded LLM sampling

The first measurement in this project where a seed controls the WHOLE stack.
`0251711` forwards the experiment seed into Ollama's sampling; previously it
reached Python's and numpy's RNG but not the model, so two runs of the "same"
seed could diverge and no A/B was readable.

Seeds 42/7/1000/2024, 2000 steps, 600-step task budget, planner cache cleared
between seeds.

## Baseline

| seed | story progress | checkpoints | reward | maps | LLM calls |
|---|---|---|---|---|---|
| 42 | PEWTER CITY (6/11) | 7 | 141.7 | 12 | 7 |
| **7** | **ROUTE 4 (8/11)** | **8** | 237.9 | 14 | 9 |
| 1000 | PEWTER CITY (6/11) | 7 | 141.7 | 12 | 7 |
| 2024 | PEWTER CITY (6/11) | 7 | 141.7 | 12 | 8 |

**1 of 4 seeds reaches Route 4. The other 3 lose the run to a backward
target immediately after Viridian Forest.**

## The seeds are genuinely differentiated, not collapsed
Worth checking rather than assuming, since three of them share an identical
reward. They take visibly different paths:

```
seed 42:   forest -> Viridian City (BACKWARD) -> Route 3 -> Route 2
seed 2024: forest -> Viridian Forest -> Viridian City (BACKWARD) -> Route 3
seed 7:    forest -> Route 3 -> Route 4 -> Route 5        (FORWARD)
```

The three failures converge on the same reward because they all end up idling
around Pewter having thrashed, not because the seed is being ignored.

## Reproducibility, verified
Two full runs of seed 42 (700 steps) produced identical task sequences and
identical headlines. The backward-target choice now reproduces
DETERMINISTICALLY per seed - it is a fixed property of the seed rather than a
coin flip, which is exactly what makes an A/B possible.

## Do NOT compare this to the previous run's 3/4
The unseeded run on 2026-08-19 had 3/4 seeds reaching Route 4. That is not a
regression and this is not a decline: those were uncontrolled samples from an
unseeded distribution, and the same "seed" meant nothing between runs. The
value here is that the number is now STABLE and attributable, not that it is
higher or lower.

## What this baseline is for
Any change aimed at the backward-target problem
([[firered-llm-target-choice-bottleneck]]) should be measured against exactly
this: **seeds 42, 1000 and 2024 currently go backward; seed 7 goes forward.**
A real fix moves some of those three forward without breaking seed 7. That
is a concrete, falsifiable target, which is what was missing before.

Remaining open options for that problem:
- Strengthen the strategy hint to name the next hop and discourage
  backtracking (prompt-only; re-measure well-formed output rate, the backend
  was tuned to a specific prompt shape).
- Reject backward targets for `navigate` tasks whose objective is a forward
  checkpoint, leaving other task types free to backtrack (behavioural; the
  trade-off is that legitimate backtracking - healing, buying balls - is
  sometimes correct).

## Unchanged
Tier 3 flat at 30.00 on every seed, party = 6 everywhere. Reward still
misranks: seed 7 got furthest and scores 237.9, while the three failures all
score 141.7 - correct ordering here, but only because the failures idled;
reward remains ~85% movement and carries no forward-progress term.
