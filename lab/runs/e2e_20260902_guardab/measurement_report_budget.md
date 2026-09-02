# Task budgets made aware of the run's remaining steps

**Date:** 2026-09-02 (same day as, and following, the `_blocked` cache fix)
**Commit measured:** this one, on `firered-gba-support`
**Harness:** `scripts/guide_bridge_run.py`, config `configs/firered_llm.json`
**Run parameters:** `steps=800`, `task_budget=600`, seeds 42/7/1000/2024
**Protocol:** cold start, planner cache shared across seeds in sequence
**Raw logs:** `budgetfix/` (gitignored, kept locally)

---

## The bug

A navigate task gets `default_budget` (600) x a 1-3x multiplier. A
measurement run is 800 steps TOTAL. So an escalated task (1200) could not
fail before the run ended, and a task that never fails never triggers a
replan.

Measured across the 13 runs earlier this day: **not one task ever failed.**
`replan_on_failure: True` and `max_replans: 3` had never fired. The LLM's
self-correction path was dead code at these settings.

`_navigate_budget_multiplier`'s own comment claims to prevent this - "capped
at 3x so one stubborn task can't quietly eat the whole run's remaining step
budget" - but the cap is measured against `default_budget`, not against the
steps actually left, so it does not.

Worst case, seed 42: at step 285 it issued `navigate: Viridian City` off the
known-wrong "Pewter is reachable via Route 22" belief, got a 1200-step budget
with 515 steps left, and spent the remaining 64% of the run on it. It walked
into Pewter City at step 466 - the place it actually needed - and got no
credit, because the task named somewhere else.

## The fix

`Harness._budget_within_run()`, applied at all three sites that set a budget:
no task may claim more than `MAX_BUDGET_SHARE_OF_RUN` (0.5) of the run's
REMAINING steps, floored at `MIN_NAVIGATE_BUDGET` (150) so the tail of a run
cannot churn out near-zero-budget tasks each costing a real LLM call.

It only binds when the budget is large relative to what is left - the
pathological case. On a full-length run (`max_steps=20000`) the cap sits at
10000+ and nothing changes.

## Live result

| seed | before | after | budget failures | attributable? |
|------|--------|-------|-----------------|---------------|
| 42   | 6/11 Pewter City | **7/11 Route 3** | **1** | **yes - mechanism fired** |
| 7    | 7/11 Route 3 | **9/11 Mt. Moon 1F** | 0 | indirect (shared cache) |
| 1000 | 9/11 Mt. Moon 1F | 9/11 Mt. Moon 1F | 0 | no change |
| 2024 | 9/11 Mt. Moon 1F | 9/11 Mt. Moon 1F | 0 | no change |

Total depth 31 -> 34, and the **first task failure in this project's
measurement history**.

Seed 42's trace, which is the whole point:

```
[285] LLM: navigate: Viridian City   <- the wrong belief, budget 257 (was 1200)
[466] CHECKPOINT: Reach Pewter City  <- physically arrives at the real goal
[542] [FAIL] Task budget exceeded    <- first task failure ever recorded
[542] LLM: navigate: Route 3         <- replan, and now it is RIGHT
[672] CHECKPOINT: Reach Route 3      <- recovered
[672] LLM: navigate: Route 4         <- heading for Mt. Moon
```

**The wrong belief did not need fixing.** The replan re-reads live RAM, so
when re-asked the LLM saw it was already standing in Pewter City and made the
correct call. The agent had walked to the right place and simply had no way
to notice. It needed permission to reconsider, not better reasoning.

## Honest limits

- **Only seed 42 is attributable.** Seeds 7/1000/2024 recorded zero budget
  failures, so the new code path never ran for them. Seed 7's 7->9 gain is
  downstream: the batch shares one planner cache across seeds in sequence, so
  seed 42 going further changed what seed 7 inherited. **One clean sample plus
  three correlated ones, not four independent confirmations** - the same
  n=1-dressed-as-n=4 trap already documented twice in this project.
- **Seed 2024's task sequence is byte-identical** before and after, confirming
  the cap is inert when it is not needed.
- **`max_replans` is dead config.** `replan_count` is assigned in two places
  and never incremented or read, so replans are unbounded. That never mattered
  while zero tasks failed; it is now live. Bounded in practice - each cycle
  costs at least MIN_NAVIGATE_BUDGET (150) steps, so an 800-step run cannot
  exceed ~5 - but it is real config that does nothing.

## Process note

The FIRST verification batch was invalid and is not counted: Ollama had
stopped on the host, so all four seeds died in 11 seconds with
`ConnectError: Connection refused` while the batch reported exit 0. This is
the exact trap [[SESSION HANDOFF]] documents. The runner now pre-flights
Ollama from inside a container and aborts on any seed that produces no
summary. Worth folding into the committed scripts - ad-hoc runners keep
rediscovering this.

## Related

[[SESSION HANDOFF]] · [[Roadmap]] · [[Current Status & Results Ladder]]
