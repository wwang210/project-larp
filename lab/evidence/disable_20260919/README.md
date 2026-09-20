# Disable-aware attack selection — 2026-09-19

## Fix

Grimer disabled Ember in the captured seed 7 battle and Scratch in seed 2024. The move scorer still treated each as usable because it had PP. Rejected selections do not consume a turn, so Disable never expired. The stale-battle watchdog eventually stopped normal fighting, then periodically retried the same unusable move.

The state reader now reads the active party member's disabled move from current battle state. The scorer excludes it from damaging moves, KO candidates and the fallback to status moves. No restriction is applied outside battle, after the timer expires, to another party member or from an opposing battler. The watchdog timing is unchanged. With no Disable restriction, the existing selection contract is preserved.

## Memory verification

The local FireRed reference's `include/battle.h` defines a 0x1C-byte DisableStruct with disabledMove at +4 and the timer in the low nibble of +0x0B. Comparing both captured battles identified gDisableStructs at 0x02023E0C: the field reads move 52 (Ember) for seed 7 and move 10 (Scratch) for seed 2024, with timer byte 0x54 in both (four turns left, original value five). The corresponding live player party indexes are 2 and 0.

The reader uses gMain.inBattle, gBattlersCount (0x02023BCC), gBattlerPartyIndexes (0x02023BCE) and gBattlerPositions (0x02023BD6) to associate the restriction with the requested player mon. These addresses apply to the existing USA v1.0 FireRed integration. No game RAM is written.

## Reproduction validation

Using the existing cascade probe and matching captured game/navigation runtime:

- Seed 7 leaves the Grimer trainer battle and is moving in the overworld by the step-90 snapshot.
- Seed 2024 leaves it and is moving by the step-70 snapshot.
- Both 160-step probes finish outside battle in B2F; these probes do not claim a cave exit or badge win.

The captures are `lab/runs/b2f7_captured_20260912/{game.state,runtime.json}` and the equivalent `b2f2024_captured_20260912` folder. The replay commands target map `(3,4)` using `scripts/cascade_probe.py GAME OUTPUT 160 3 4 --runtime RUNTIME`. The snapshots preserve navigation and selected battle runtime, not every harness/process field. Replay logs are stored beside this report.

## Tests and measurement scope

188/188 existing regression checks and 34 unittest checks pass. Six new tests cover disabled damage/KO selection, legal status fallback, clearing Disable, party ownership, timer expiry/field mode, and opponent isolation. An initial regression failure exposed an unintended fallback change when disabled_move was zero; that was corrected before the final fresh runs. The initial fresh-run attempts were stopped and excluded.

Final fresh measurements use seeds 7 and 2024, cold caches, 12,000-step budgets and target checkpoint 11 (Badge 2). Both runs completed under `lab/runs/disable_natural_checked_20260919`. Seed 2024 won Badge 2 in 9,043 steps / 921.74 seconds; independent reload confirmed two badges, Pikachu Lv26 at 62/62 HP, Thunderbolt 13 PP. Seed 7 exhausted 12,000 steps / 1,011.60 seconds at Mt. Moon 1F (23,18), one badge, fossil not collected. Its remaining problem is traversal, not the captured Disable stall. These two runs therefore achieved 1/2 Badge 2 successes within their budgets. These runs will not establish Badge 3 reliability; the previously recorded gym and Captain-route stalls remain separate work.

The focused `check_runtime.py` probe drives the existing trainer-battle executor and records its observations in `runtime-replacement.json`. Disable is correctly read for Mankey, and does not carry over to its replacement after fainting. This fixture did not demonstrate natural timer expiry before fainting; timer expiry is unit-tested. The code does not yet handle other temporary move restrictions such as Encore or Taunt.

The 100-step rechecks in `lab/runs/disable_checked{7,2024}_20260919` also pass the original frozen fight with the final code; seed 7 subsequently reports another in-battle state after its step-90 overworld snapshot. The retained 160-step replay logs precede only the correction to the no-Disable/empty-slot fallback; the Disable reader and exclusion behavior are identical. Fresh checked runs use the final source hashes recorded in their summaries.

Next work remains: seed 7's cave traversal, seed 42's Vermilion Gym stall and seed 1000's Captain-route recovery. No new Badge 3 reliability result is claimed by this change.
