# Multi-seed measurement — 2026-08-19, after the three cursor fixes

Re-run after `7800202` (fight_with_move cursor), `9df25c6` (attempt_catch
cursor) and `8af6e39` (forced-switch party screen). Same methodology: seeds
42/7/1000/2024, `guide_bridge_run.py`, live Ollama + mGBA, 2000 steps,
600-step task budget, planner cache cleared between seeds.

## Result

| seed | story progress | checkpoints | reward | final map |
|---|---|---|---|---|
| 42 | **ROUTE 4** (8/11) | 8 | 267.6 | ROUTE 4 POKEMON CENTER 1F |
| 7 | PEWTER CITY (6/11) | 7 | 141.7 | PEWTER CITY POKEMON CENTER 1F |
| 1000 | **ROUTE 4** (8/11) | 8 | 361.7 | ROUTE 3 |
| 2024 | **ROUTE 4** (8/11) | 8 | 367.4 | ROUTE 3 |

**3 of 4 seeds reach Route 4.** Compare the pre-cursor-fix baseline, where
`navigate: Route 4` failed its budget on every seed and no seed passed
Route 3.

## The seeds now DIVERGE - the measurement finally has real variance
Every previous multi-seed run in this project produced byte-identical
summaries, which is why they were reported as "n=1 with four confirmations of
determinism, not n=4". That is no longer true: the four seeds differ in story
depth, reward, final map and task sequence.

The likely cause is that the fixed battle/catch paths introduce genuine
game-side RNG (catch rolls, battle outcomes, encounter timing) that the
previously-hanging code never reached - a hang is perfectly reproducible.
Note this is variance the SEED does not necessarily control: `cfg.seed` seeds
Python's RNG, not Ollama's sampling and not the emulator's internal RNG. So
treat these as four samples with real spread, but not as four cleanly
seed-controlled replicates.

## Two distinct walls, and they are different in kind

**1. Mt. Moon (seeds 42, 1000, 2024) - the real frontier.**
The good seeds walk `Route 3 -> Route 4` in ~141 steps, then
`navigate: Mt. Moon 1F` fails its FULL 600-step budget, repeatedly:

```
[OK]   navigate: Route 4       (141 steps)
[FAIL] navigate: Mt. Moon 1F   (600 steps, budget exceeded)
[FAIL] navigate: Mt. Moon 1F   (600 steps, budget exceeded)
```

Unmeasured as yet whether this is another hang, a routing gap, or Mt. Moon
simply being far. Worth applying the same budget-accounting probe that
diagnosed Route 3 (walking vs battle vs stuck) before assuming anything - the
last three "navigation walls" all turned out to be hung menus.

**2. Seed 7 - the LLM chose a BACKWARD target.**
Nothing was wrong with navigation here. After reaching Viridian Forest the
LLM issued `navigate: Viridian City` - backwards, away from Pewter - which
burned 600 steps, then thrashed on Route 2 for the rest of the run:

```
[OK]   navigate: Viridian Forest (59 steps)
[FAIL] navigate: Viridian City   (600 steps)
[FAIL] navigate: Route 2         (600 steps)
```

This is decision quality, not execution: a guide/prompt problem. It is also
the single clearest evidence so far that the LLM layer - not the planner - is
now a real source of lost runs.

## Tier 3 is STILL flat at 30.00 - the reward caveat is answered
An open question from `272d24f` was whether the earlier "reward misranks
progress" analysis was distorted by catching being silently broken (tier 3 is
dominated by `party_size_increased`). It was not. Every seed here ends with
**party = 6** (catching demonstrably works now) and every seed still scores
**t3 = 30.00 exactly**. Tier 3 does not move with progress, catches, or
battles won.

So the original finding stands, now on firmer ground: the reward has no
forward-progress signal, and story depth remains the honest measure. Note
reward would ALSO have ranked these runs wrongly - seed 1000 and 2024 score
~362-367 while seed 42, which got just as far and ended deeper in, scores
268.

## Infrastructure notes
- `guide_bridge_run.py`'s wall-clock cap was raised from 1.2 to 3.0 s/step; a
  2000-step run had been killed at ~1600 because seconds-per-step rises with
  depth (battles now resolve instead of hanging, and cost 35-120x a step).
- The multi-seed runner now PRE-FLIGHTS Ollama from inside a container and
  aborts if any seed produces no summary. A dead Ollama had previously
  produced a "successful" 4-seed batch in 8 seconds, all four crashed.
