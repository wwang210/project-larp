# Instrumented seed-42 run — 2026-09-09

## Result

An uninterrupted cold-cache run on `6a51704` earned Badge 2 in **9,916 steps**
and **886.64 seconds**. Reload plus 120 neutral frames verified two badges,
outside battle in Cerulean Gym `(9,6)`. Pikachu finished **Lv26, 62/62 HP**,
with ThunderShock retained and Thunderbolt at **13/15 PP**.

This exactly matches the previous run's step count and final party/moves.
The timing difference from 898.12 seconds is not a demonstrated speedup;
machine load differed. No planner, preparation, battle or recovery behavior
was changed. The original natural fixture already holds the Boulder Badge;
this run gained the Cascade Badge, not both badges from a new game.

## Where steps went

The production observer accounts for all **9,916 steps**, with no remainder:

- Navigation: **4,307 (43.4%)**.
- Training intent: **3,032 (30.6%)**.
- Healing-trip intent: **1,959 (19.8%)**.
- Observed battle state: **526 (5.3%)**.
- Gym approach: **92 (0.9%)**.

These are action-boundary labels. An action can execute several emulator inputs,
including an entire encounter, so the battle label is not total battle duration
and training intent is not pure walking. Costs are harness steps, not frames or
seconds. The transition log recorded **153 map/region transitions**, including
revisits. Aggregate location and activity totals independently equal 9,916.

## Center excursions

There were **25 complete Route 4 → Cerulean Center → Route 4 excursions**, costing
**1,560 steps (15.7% of the whole run)**. Each cost 61–64 steps. Of these steps,
**274** were spent inside the Center and **1,286** outside it. Excursions begin
at the observed departure transition, excluding the action that crosses out
of Route 4; they end at the observed return transition.

Healing-trip intent costs more than these excursions because it also includes
travel within Route 4 before crossing the boundary and other healing activity.
Do not add the two totals: they overlap.

The final departure at step **9,775** entered the Center at **9,803**, spent
11 steps inside, and then proceeded to the gym. It correctly has no Route 4
return. Its remaining 141 steps include the gym, not just healing travel.

On the 25 completed excursions, observed Pikachu HP at departure ranged from
**45.2% to 69.2%**, averaging **60.2%**. This is consistent with the existing
70% healing threshold; the evidence does not show pointless full-health trips.
The recorded readiness is included for each departure. It does not identify
every possible trigger such as status or PP independently.

## Fossil hotspot

B2F `(13,12)` accounts for **533 steps** in the new action-interval accounting:
**501 outside battle**, **32 in battle**. Its longest contiguous occupancy
spans **520 steps**, including the action that eventually leaves the tile.
Outside battle does not prove every step was wasted—dialogue can be legitimate—
but this is the clearest concentrated candidate for recovery/interaction waste.

The older execute-hook counter reports **535 visits**, exactly as in the prior
baseline. Visits and accounted action intervals are different observations;
do not substitute one for the other or describe this as a two-step improvement.

## Next change to investigate

First isolate why the fossil interaction holds `(13,12)` outside battle for
roughly 500 steps, using the saved region state and ordinary production action
path. Verify a proposed fix against normal dialogue as well as the stalled
case before rerunning from the original fixture.

Healing travel is the larger recurring cost, but its safety purpose is real.
Investigate whether equivalent training is reachable closer to the Center
before relaxing the HP threshold. No closer training patch or reduced-healing
strategy has been verified by this measurement. Keep the Lv26/Thunderbolt and
pre-gym recovery requirements intact in any comparison.

## Reproduction and evidence

Local run directory: `lab/runs/instrumented_seed42_20260909/42`.
Verified save: `42/verified.state` under the batch directory. The save remains
local; the portable evidence archive contains logs, summaries and verification,
not the ROM, emulator states or policy weights.

`docs/instrumented-seed42-2026-09-09.json` contains the analysis.
`docs/instrumented-seed42-2026-09-09-evidence.zip` preserves source hashes,
settings, task/progress/transition logs, and independent verification.

```powershell
python lab/scripts/profile_instrumented_run.py lab/runs/instrumented_seed42_20260909/42 docs/instrumented-seed42-2026-09-09.json
python lab/tests/test_instrumented_profile.py
```

Three analysis tests pass: complete/unfinished excursions, non-Center returns,
and stationary spans across periodic observations. The gameplay source stayed
fixed throughout the 20,000-step-budget run; checkpoint 11 stopped it early.
This confirms seed 42 again, not reliability across seeds 7 and 1000.
