# Cascade Badge: controlled victory, end-to-end navigation still blocked

## Confirmed result

A continuous game history advanced through saved probes from Mt. Moon to
Cerulean, healed and trained, entered the gym, fought Misty, and earned the
Cascade Badge. All progress used normal game inputs; no party levels or badge
flags were written.

The successful gym-task replay ended at step 3632 in
`lab/runs/cascade_gym_train6.log`. Both Staryu and Starmie had zero HP;
`badge_count` then changed from 1 to 2 in Cerulean Gym. Reloading the winning
state, advancing the closing dialogue, saving again, and reloading again
confirmed **two badges**, overworld control, and position `(9,6)` in map `(7,5)`.

**This is not a successful natural-start LLM run.** The fresh seed-42 run
finished 12,000 steps in Mt. Moon 1F `(18,37)` with one badge. Navigation from
the natural fixture still needs work.

## What the victory actually required

Pikachu started at level 10. The training executor moved it into the lead
through the party menu, fought wild encounters, and returned to Cerulean's
Center for recovery. Initial Misty attempts at levels 23–25 lost to Starmie.
Later attempts eventually won with **Pikachu level 34**, ending at 33/78 HP.

Pikachu's final moves were **Quick Attack, Growl, Tail Whip, Thunder Wave**.
It did **not** learn Thunderbolt successfully. The earlier battle-menu driver
had overwritten ThunderShock while learning Quick Attack. A dedicated
move-forgetting-screen handler now exists, but the subsequent training run
still missed Thunderbolt. Do not describe this as a demonstrated level-26
Electric-counter victory. Repeated gym losses supplied additional XP before
the eventual win; this remains an inefficient preparation policy.

## Verified route and capabilities

- Mt. Moon B2F `(5,10)` crosses into B1F `(39,4)`, the eastern component.
- B1F `(45,4)` exits onto Route 4 east.
- Route 4 east requires directional ledge traversal. After adding it, the
  targeted probe reached Cerulean in 43 steps from Route 4 `(69,11)`.
- The fossil obstruction can be cleared by deliberate interaction. Route
  selection must avoid unnecessary NPCs while permitting required interactions.
- Cerulean Center is reachable. The nurse restored fainted members, HP, move
  PP, and status; the agent subsequently left the Center.
- Misty is object template 3 in Cerulean Gym. Her coordinates are read from
  the loaded map's object templates, and the normal navigator approaches her.
  Deliberate A input starts the fight; contact alone was not assumed.
- A real `battle: Misty` task now drives preparation and gym approach rather
  than falling back to random policy inputs inside the gym.

## Fixes and findings

### Navigation freezes

The new four-seed cold baseline on `def8b8c` exposed a regression: **all four
seeds stalled in Viridian at `(8,12)` / `(8,13)`**. Distant NPCs appear and
disappear as the camera moves. Replanning the entire shortest path on every
step selected opposite detours forever. The planner now keeps a chosen path
until the next edge is obstructed, its goal changes, or the player leaves it.

After taking a fossil, repeated A-based recovery reopened the scientist's
dialogue indefinitely. Recovery now dismisses with B; intentional interaction
is a separate navigation action. Ordinary tile-frontier goals no longer exempt
NPCs from avoidance.

Collision bits alone excluded jumpable ledges. The terrain reader now includes
ledge tiles with immutable directional constraints, persisted with the map
cache. These constraints are distinct from transient learned blocked moves.

### Battle state and move data

The battle reader now uses the engine's `gMain.inBattle` bit at
`0x03003529 & 2`, rather than battle scratch bytes that can remain populated.
The `gMain` base was independently located through controlled key-state changes
and the flag compared with saved battle/overworld screenshots. The old
watchdog implementation still exists; its remaining heuristics need review.

The hand-transcribed move table contained **93 incorrect entries out of 173**
when compared with the pinned FireRed definitions. In particular, ThunderShock
was Psychic / zero power. The replacement generates all 355 entries from one
source revision. Accuracy zero is interpreted as an always-hit move for scoring.

Encounter transitions also exposed transient badge values, including a false
two-badge reading on Route 4. Badge changes now require a later matching read
at least 60 emulator frames away. The victory was additionally verified by
reloading the resulting save and by the actual Misty battle history.

### Training and measurement

Training is default-on, gated on the **healthy counter actually being in the
lead**, and disabled while returning for recovery. Misty tasks have enough
budget to train and heal. Nurse confirmation polls actual recovery instead of
assuming two A presses are enough.

Cold-run diagnostics now record regions, final position, party levels/HP,
screenshots, and reusable saves. The legacy `STORY_ROUTE` high-water score is
still present and is **not** sufficient to describe progress. Its route order
has not been presented as fixed.

## Measurements

- Frozen `def8b8c`, cold, 2,000 steps each, seeds 42/7/1000/2024:
  all ended Viridian `(8,12)`, one badge.
- Path-retention change, cold seed 42, 2,500 steps:
  reached Mt. Moon B2F; ended `(12,19)`, one badge.
- Later frozen source snapshot, cold seed 42, 12,000 steps:
  ended Mt. Moon 1F `(18,37)`, one badge; no Cerulean visit.
- Controlled gym-task replay from a previously reached Cerulean/gym save:
  second badge confirmed, with the level-34 limitation above.
- Final regression suite: **175/175 passed**, including path retention,
  counter selection, PP/status healing, nurse confirmation, generated move
  data, always-hit moves, engine battle lifetime, and transient badge rejection.

The 12,000-step run used a frozen source snapshot before the final small
training-gate/scoring/test cleanups. It is a measured failure, not an exact
measurement of the final commit. No final-commit multi-seed success is claimed.

## Local evidence and restart points

Paths below are relative to the repository. Raw states remain local and are
excluded by the repository's existing ignore rules.

- Verified victory: `lab/runs/cascade_victory/confirmed/final.state`
- Victory screenshot: `lab/runs/cascade_victory/verified.png`
- Winning task: `lab/runs/cascade_gym_train6/final.state` and
  `lab/runs/cascade_gym_train6.log`
- First Cerulean arrival: `lab/runs/cascade_ledges/final.state`
- Healed Cerulean party: `lab/runs/cascade_ready/final.state`
- Fresh failure: `lab/runs/cascade_natural/42/summary.json` and
  `lab/runs/cascade_natural_42.log`
- Four-seed baseline: `lab/runs/cascade_baseline/<seed>/summary.json`

Replay a production gym task from `lab/` inside the lab Docker image:

```sh
python scripts/cascade_gym.py runs/cascade_ready/final.state runs/gym_recheck 10000
```

## Next work

1. Make the natural-start LLM route reach the already demonstrated B2F exit,
   rather than returning to Mt. Moon's west entrance. Measure region transitions
   and final position, not just the old depth score.
2. Resolve level-up prompts reliably, preserve ThunderShock, and explicitly
   verify Thunderbolt in the moveset before claiming Electric-counter readiness.
   Replay a controlled Misty test near level 26 before another long grind.
3. Add a bounded response to gym losses and measure the completed path on
   multiple cold seeds. A successful saved-game replay is not that result.

## Source references

- [Pinned move definitions](https://github.com/pret/pokefirered/blob/c75f352304d529f6ba92d4f74b9cf8b5c3810788/src/data/battle_moves.h)
- [Move IDs](https://github.com/pret/pokefirered/blob/c75f352304d529f6ba92d4f74b9cf8b5c3810788/include/constants/moves.h)
- [Main structure](https://github.com/pret/pokefirered/blob/c75f352304d529f6ba92d4f74b9cf8b5c3810788/include/main.h)
- [Ledge behaviors](https://github.com/pret/pokefirered/blob/c75f352304d529f6ba92d4f74b9cf8b5c3810788/include/constants/metatile_behaviors.h)
- [Misty map and script](https://github.com/pret/pokefirered/tree/c75f352304d529f6ba92d4f74b9cf8b5c3810788/data/maps/CeruleanCity_Gym)
