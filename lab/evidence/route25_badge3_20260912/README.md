# Route 25 fix and uninterrupted Thunder Badge — 2026-09-12

## Verified result

Seed 42 completed Badge 2 to Badge 3 in one uninterrupted cold-cache run: **2,600 steps, 210.57 seconds**, starting from the previously verified Cascade Badge save. Independent reload plus 120 neutral frames confirmed three badges outside battle in Vermilion Gym (5,3). Pikachu finished at **Lv32, 56/74 HP**, retaining Thunderbolt with 9 PP. The run recorded zero whiteouts.

This run completed Bill and the S.S. Ticket, the Cerulean Rocket, the Underground Path, the S.S. Anne Captain, teaching Cut, healing, the gym switches and Surge. It supersedes the earlier result that only demonstrated a controlled gym continuation. It does not by itself demonstrate a natural-start win or training an underlevelled Surge counter: trainer battles along the route raised Pikachu from level 26 to level 32.

## Root cause

The planner already knew Bill's cottage warp at (51,4). At Route 25 (20,4), a trainer at (30,3) entered the camera's object list and blocked the walking route. The planner then chose the unrelated west exit toward Route 24 before trying an interaction along the route to the requested destination. Walking west removed the trainer from view, making the east path appear clear again. This repeated between roughly x=10 and x=20.

The fix keeps NPC-free walking detours first. When an exit leads directly to the explicit destination and walking cannot reach it, the planner tries the existing interaction route before another exit. Existing conversation exhaustion still prevents repeatedly reopening an unchanged conversation, and a genuinely unavailable interaction permits fallback. No hardcoded Route 25 coordinates were added to navigation.

## Reproduction and checks

The same captured game (`latest.state`) and navigation runtime (`latest_runtime.json`) from the September 10 failed run were restored for both probes. The older `final.state` does not have a final runtime partner; use the matching latest pair.

- Control: 150 steps, still Route 25 (12,5), repeating the route switch.
- Fixed: Sea Cottage reached at step 112, with ordinary trainer battles along the way. This navigation-only probe does not exercise the story helper's healing policy; the uninterrupted run does.
- Existing regression runner: 188/188 passed.
- Additional unittest suite: 28 passed, including direct destination blocked by an NPC, exhausted conversation fallback, and a walkable detour taking priority over interaction.

Replay fixture hashes are in `replay.json`. `control.log` and `fixed.log` record each navigation action. `uninterrupted42.summary.json` includes the starting fixture and gameplay source hashes; `uninterrupted42.verification.json` records the independent reload check.

## Four-seed natural-start measurement

Seeds 42, 7, 1000 and 2024 were launched with separate cold caches, 15,000-step budgets and target checkpoint 13. Each uses the natural fixture, which already has the Boulder Badge; none starts a new game. All four completed their budgets without reaching Badge 3: **0/4 natural-start wins**. This is a measured result for these runs, not a population success-rate estimate. Concurrent runs share the Ollama server, so their wall times are not directly comparable to the isolated uninterrupted run.

## Scope

The gameplay change is limited to `tesserack/frontier.py`; regression coverage is in `tests/test_navigation_interactions.py`. Raw saves, screenshots and bulk natural-run logs remain local under `lab/runs`. No ROM bytes, game RAM flags, party stats or coordinates were edited to obtain the results.

## Additional failure diagnosed during the batch

Two seeds stop in a real scientist battle at B2F (14,11). The enemy is Grimer. Seed 7 repeatedly selects Charmander's Ember; seed 2024 selects Mankey's Scratch. In each case Grimer has disabled that move. The game rejects the selection without advancing a turn; the HP-based watchdog eventually suppresses fighting, and its periodic retry chooses the same disabled move again.

This cause is screenshot-confirmed on saved copies by selecting the policy's chosen move: `seed7-ember-disabled.png` and `seed2024-scratch-disabled.png`. The original measured runs were not modified. Inspection outputs include the chosen slot, party moves, enemy HP and watchdog state. Raw paired captures remain at `lab/runs/b2f7_captured_20260912` and `lab/runs/b2f2024_captured_20260912`.

The diagnostic script can be run from `lab` in the normal emulator container as `python evidence/route25_badge3_20260912/inspect_battle.py GAME_STATE RUNTIME_JSON OUTPUT_PNG`. It reads the production move choice, then selects that move with ordinary controller input to expose the rejection message. It is a screen diagnostic, not a substitute battle executor or a fix. Runtime captures retain selected harness fields, not every process field.

Next correction: use current battle move restrictions when choosing an attack, including the active battler's disabled move. The pinned FireRed reference declares `DisableStruct.disabledMove` in `include/battle.h` and checks it in `src/battle_util.c`. Its concrete runtime address and handling in this project's reader still need verification. Do not present another watchdog timeout as the fix, and do not claim Disable handling is implemented by this commit.

## Completed natural-start results (recorded 2026-09-13)

All runs used 15,000 steps and the same gameplay source. Per-run summaries are included as `naturalSEED.summary.json` and compact results as `natural-results.json`.

- Seed 42: two badges, Vermilion Gym (2,11), 1,655.25 seconds. Bill, Ticket, recovered Dig and Cut are confirmed; switches remain closed. The run spent 4,001 steps at (2,11). Pikachu ended level 31, 66/72 HP. The gym stall is not yet diagnosed.
- Seed 7: one badge, Mt. Moon B2F (14,11), 1,270.46 seconds. Confirmed disabled Ember selection against Grimer.
- Seed 1000: two badges, Cerulean City (19,26), 1,247.24 seconds. Bill, Ticket and recovered Dig are confirmed, but Cut is absent. The Captain task loops in Cerulean after Vermilion had been visited; the route recovery is not yet diagnosed.
- Seed 2024: one badge, Mt. Moon B2F (14,11), 1,251.54 seconds. Confirmed disabled Scratch selection against Grimer.

The accepted plan is complete: Route 25 reproduced and fixed, Badge 2-to-3 independently verified after one uninterrupted run, and the four-seed natural-start batch measured to its fixed budget. Full natural-start reliability remains unresolved. Prioritize Disable-aware move selection, then replay seed 42's gym stall and seed 1000's Captain-route recovery using their final game/runtime pairs. Do not call the original Route 25 loop the remaining blocker: both natural seeds that reached Bill obtained the Ticket.
