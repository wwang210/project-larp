# Uninterrupted Badge 2 validation - started 2026-09-08

## Confirmed result

Seed 42 completed one uninterrupted run to the Cascade Badge in **9,916 steps**
(**898.12 seconds**, 29 LLM calls). No saved-state continuation or manual input
was used. An independent reload confirmed two badges before and after 120 neutral
frames, outside battle in Cerulean Gym `(9,6)`.

Pikachu finished at **Lv26, 62/62 HP**, with ThunderShock, Quick Attack, Slam,
and **Thunderbolt (13/15 PP)**. The production Misty task took 5,361 steps,
including preparation. Training and healing were part of the same LLM run.

Seeds 7 and 1000 were interrupted before their 20,000-step budgets completed.
On resuming the session, neither container remained and neither had a final
summary or final save. Their last progress records were step **12,800** at B2F
`(31,11)` and step **12,400** at B2F `(15,8)`, respectively. The reason the
containers stopped is unknown. These are incomplete attempts, not completed
budget failures. The batch has **one verified success and two incomplete runs**;
it does not establish multi-seed reliability or a 1/3 success rate.

## Method and scope

- Gameplay code: commit `6412e62`; copied into each container before execution.
- Seeds: 42, 7, 1000; identical 20,000-step budgets; stop at checkpoint 11.
- Empty navigation cache for each run. No injected route or tile objectives.
- Real `Harness.run()` with the configured Ollama planner; task default budget
  150, with production navigation/gym budget adjustments unchanged.
- The fixture `data/firered_start_natural.state` starts in Pallet Town with an
  existing party and **one badge**. This does not test a new game or beating Brock.
- SHA-256 checksums of the fixture and gameplay source are stored in each summary.
- Runs execute in separate containers and write separate metrics directories.
- Wall-clock times include concurrent CPU/GPU load and are not isolated speed benchmarks.

## Measurement tooling

`cold_bridge_check.py` now accepts an optional target checkpoint, records
success/budget/timing/provenance, isolates metric outputs, and captures the final
save through the harness finalization hook **before emulator teardown**.

Three initial attempts were stopped when inspection exposed the old script's
post-teardown final-read bug. They are excluded and explicitly marked in
`lab/runs/uninterrupted_badge2_20260908/ABORTED.txt`. The corrected runs restarted
from the fixture, never from those aborted saves.

Lifecycle smoke runs verified capture at both success and budget exhaustion.
`verify_badge_run.py` independently reloads final saves; its positive control
accepted the earlier winning save, and its negative control rejected a one-badge
save. It sends no gameplay inputs.

## Evidence and reproduction

All local acceptance evidence is in
`lab/runs/uninterrupted_badge2_20260908_verified/`.

- Seed 42: `42.log`, `42/summary.json`, `42/verification.json`.
- Winning save: `42/verified.state`; screenshot: `42/verified.png`.
- Batch settings and excluded attempts: `manifest.json`.

Inside the lab image, with isolated output directories:

```sh
python scripts/cold_bridge_check.py 42 20000 runs/acceptance/42 11
python scripts/verify_badge_run.py runs/acceptance/42
```

Repeat the first command with seeds 7 and 1000. The seed controls Python/NumPy
and LLM sampling; all runs begin from the same emulator fixture.

## Current failure evidence

Seed 7 repeats B2F `(31,11)`. Its screenshot has no dialogue, but the log repeatedly
reports `[DIALOG-UNBLOCK]` deleting a learned blocked move there. The recovery
branch in `harness.py` treats three non-moving steps as dialogue and clears the
tile's blocked moves without verifying that dialogue was present. This is a
concrete candidate for the staircase loop, not a completed root-cause isolation.

Seed 1000 repeats B2F `(15,8)` beside the scientist after the fossil interaction,
with the scientist's conversation repeatedly on screen. The exact cause has not
been isolated. No gameplay changes were made during this acceptance batch.

## Next work

The uninterrupted seed-42 milestone is demonstrated. Multi-seed acceptance
remains open: rerun seeds 7 and 1000 from the original fixture to the full budget
in new output directories. Their existing snapshots can separately support
targeted diagnosis of the two B2F loops; snapshot continuations must not count
as uninterrupted acceptance runs. Fixing those loops takes priority over speed
optimization, but this measurement commit does not claim either loop is fixed.
