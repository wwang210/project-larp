# Badge 3 and B2F findings — 2026-09-10

## Result and limits

The Thunder Badge is verified in a controlled continuation: 44 steps, 10.24 seconds, badge bitmask 7/count 3, independently reloaded and advanced 120 neutral frames. Pikachu entered at level 31 and finished at level 32 with 27/74 HP and Thunderbolt retained. The starting save was inside Vermilion Gym with the switches already open, following separately exercised story, healing, Cut and puzzle continuations. This is not an uninterrupted Badge 2-to-3 success and does not demonstrate training an underlevelled Surge counter.

A fresh, cold-cache seed 1000 run cleared Mt. Moon and won Badge 2 in 9,520 uninterrupted steps (823.02 seconds). Reload verification confirmed two badges and level 26 Pikachu at 62/62 HP with Thunderbolt. The natural fixture already has the Boulder Badge; this is not a new-game run. No four-seed reliability claim is made.

The final uninterrupted Badge 2-to-3 attempt failed after 6,000 steps (225.35 seconds), ending on Route 25 (13,4), with two badges and a healthy level 29 Pikachu. Bill was not helped. Route 25 navigation before the cottage remains the next blocker.

## B2F diagnosis and fix

The natural seed 1000 control spent 5,356 of 8,000 steps at Mt. Moon B2F (15,8). After taking the fossil, the planner repeatedly pressed A on the scientist, recovery closed his dialogue with B, and the next planner action reopened it. The emulator itself was still processing input.

The planner now remembers a deliberate interaction through its open UI. If the conversation closes without durable progress, that live NPC position is excluded from further interaction routing. Story, item, badge or party changes allow another attempt; an NPC moving away does not create a phantom wall. Inputs while dialogue is open no longer become blocked walking edges.

Matched 300-step replays restore the same game and navigation runtime. The control stays at (15,8). With interaction suppression and the old dialogue guard still enabled, the agent reaches B1F at step 134 and Route 4 east at step 142. This isolates the interaction fix from the dialogue guard change. The earlier isolated1000 probe mocked the lock reader and was not a valid isolated control; isolated_retry1000 is the corrected evidence.

A separate pre-fossil stall needed a latched fossil interaction: generic B dismissal could decline the choice. The production fossil handler reached Route 4 east at step 179 from the captured game/runtime pair.

## Other changes

- Added production story executors for Bill, Rocket, Captain, Nurse, Cut, Vermilion travel and the Surge puzzle/fight, with event-based completion.
- Added safe Cut teaching to an empty slot on a supported compatible party member, preserving existing moves. Full movesets are intentionally unsupported by this helper.
- Added Surge readiness checks for level, attack effectiveness, HP, PP, lead selection and losses; training uses the same level target. The winning fixture was already above that target. Encounter ranking is an unweighted heuristic, not a probability, and catching a Ground counter was not live-verified.
- Refresh gym geometry after the confirmed switch event, so the opened barrier is traversable.
- Detect the actual forced replacement menu before the battle watchdog. A Route 25 reproduction with the watchdog already used now exits battle in five steps and completes whiteout recovery/healing by step 14. It loses that battle; the test demonstrates recovery, not a win.
- Added paired game/navigation snapshots, optional save-state hashes, source checks and production-path probes. These preserve navigation and selected battle runtime, not the entire process or LLM state.
- Added generated encounter/gym-leader data and next-gym readiness reporting.

## Validation

Final checks: `python tests/test_regressions.py` — 188/188 passed; `python -m unittest discover -s tests -p 'test_*.py'` — 25 passed, both in tesserack-lab:gba. Badge 2 and Badge 3 verification used scripts/verify_badge_run.py (Badge 3 with --badge 3).

Selected summaries and verification JSON are stored beside this report. Their source hashes record the code used for each measurement; later fixes were not retroactively measured by earlier wins. ROMs, raw save states, the reference clone and bulk exploratory output remain local.

Local evidence under lab/runs:
- badge3_surge_battle_direct_20260910/42 — controlled win and verification.
- b2f_fixed_natural1000_20260910/1000 — fresh Badge 2 run and verification.
- b2f_runtime_repro1000_20260909/1000 — natural freeze control.
- b2f_scientist_control1000 and b2f_scientist_isolated_retry1000 — matched replay logs.
- b2f_fossil_runtime_pending — pre-fossil replay.
- route25_forced_switch_20260910/42 — replacement recovery.
- badge3_uninterrupted_final_20260910/42 — remaining Route 25 loop.

## Next experiment

Restore the final Route 25 game and navigation snapshot, diagnose the repeated positions and approach Bill's cottage. The source map identifies the cottage warp at (51,4); an explicit approach is an untested candidate, not an implemented fix. Then repeat an uninterrupted Badge 2-to-3 run before claiming route reliability.

Reference: pret/pokefirered source pinned at c75f352304d529f6ba92d4f74b9cf8b5c3810788; gameplay advances through controller input, without RAM writes or teleports.
