# Mt. Moon exploration and Misty preparation - 2026-09-08

## Current result: the natural-start party earned the Cascade Badge

Cold seed 42 reached Cerulean at step 4519. Continuing that same game's
step-4800 save through the production Misty task trained Pikachu from Lv12
to Lv26 through wild encounters and healing. After 5,000 continuation steps,
a final 24-step continuation beat Misty at **62/62 HP**, with **Thunderbolt
13/15 PP** and **two badges verified after reload**. ThunderShock was retained.
Final moves: ThunderShock, Quick Attack, Slam, Thunderbolt.

This was one saved game history across bounded continuations, **not one
uninterrupted LLM run or multi-seed success**. The continuations reused the
production task dispatcher, with no manual walking or party/badge RAM edits.
No gym-loss grinding was used for this natural-start party.

- Winning save: `lab/runs/remaining_natural_misty/verified.state`.
- Navigation log: `lab/runs/remaining_natural.log`.
- Training log: `lab/runs/remaining_natural_gym.log`.
- Final fight log: `lab/runs/remaining_natural_misty.log`.
- Prior save for repeating preparation: `lab/runs/remaining_natural/latest.state`.

## Separate controlled gym result

The production Misty task now wins with **Pikachu Lv26 and Thunderbolt**, ending
at **62/62 HP**. Reloading confirms two badges and no battle. Thunderbolt has
13/15 PP remaining; the final moves are Quick Attack, Thunderbolt, Tail Whip,
and Thunder Wave.

The replay starts from `lab/runs/cascade_gym_train5/latest.state`, an inherited
Lv25 fight already underway. That old attempt loses. The task then heals,
trains on Route 4, learns Thunderbolt at Lv26, heals again, returns to Misty,
and wins at step 523. This is a saved-game preparation test, not a fresh-start
end-to-end victory.

- Verified save: `lab/runs/remaining_gym/verified.state`.
- Log: `lab/runs/remaining_gym.log`.
- Tracked facts: `docs/misty-learning-evidence-2026-09-08.json`.

## Learning failure and fix

The previous handler recognized only the move-selection summary. Repeated B
presses could decline the earlier learning question. The executor now owns the
whole learning script, accepts learning, answers NO to stopping, waits for the
summary, and reads its actual cursor before choosing a replacement. It uses the
summary's XP recipient rather than assuming the active battler is learning.
Priming and outcome dismissal check for learning before each B press.

Verified FireRed addresses: script PC `0x02023D74`, learning script range
`0x081D8A1B..0x081D8A63` (exclusive end), summary recipient `0x0203B16C`, and
cursor `0x0203B16D`. These are for the project's ROM, not arbitrary revisions.

Three real Quick Attack saves (introductory text, yes/no, selection screen)
all learn Quick Attack while retaining ThunderShock. The Lv25-to-26 gym replay
separately verifies Thunderbolt through production task/battle dispatch.

## Preparation gates

- Pikachu must reach Lv26 and actually know Thunderbolt. Other candidates need
  a damaging move effective against Water.
- Exhausted counter-move PP triggers healing even if Quick Attack has PP.
- Disabled training cannot silently pass an underlevelled party into the gym.
- Two gym losses block further Misty attempts for that harness run, even when
  the planner issues a new task. This counts gym whiteouts, including its other
  trainers. The failure reason requests a strategy change. The counter reads
  the verified battle-result byte at `0x02023E8A` (1 won, 2 lost), rather
  than relying on a map transition that can lag the end of the battle.
- Missing moves fail visibly. Automatic move-relearner recovery for saves that
  already missed their learning opportunity is not implemented.

## Navigation diagnosis and change

The failed 12,000-step seed-42 graph has no learned route to Cerulean. Its goal
selection chooses the Mt. Moon front door `(18,37)` because Route 4 west is the
nearest node with an untried exit. B2F `(5,10)` remains untried farther away.
The successful probe's topology was not loaded by that deliberately cold run.

The fallback now selects the least revisited region with untried exits, using
distance to break ties. Counts increase on region entry, not walking steps,
and remain run-local. A nearby inaccessible exit cannot always win solely by
proximity. Known routes retain their higher priority. No Mt. Moon coordinates
or successful-probe cache are injected.

## Validation

Cold seed 42 reached the eastern B1F component at step 4424, Route 4 east at
4433, and Cerulean by step 4519. The LLM then issued `battle: Misty`, selected
Pikachu, trained, and healed. The run was stopped around step 4900 and its
step-4800 save retained for a production-task preparation continuation. This
was a cold planner from the natural fixture, with no successful-probe cache.

The fossil room still cost hundreds of steps, but the run cleared it.
No claim of a fast or multi-seed route is made.

Regression suite: **182/182 passed**. Both the earlier controlled save and
the natural-start party now have separately verified Lv26 Thunderbolt wins.
Final additions to the PP/loss guards were covered by regressions; the final
24-step gym continuation also ran the final source.

Reproduce inside the lab Docker image, from `/app`:

```sh
python scripts/verify_move_learning.py runs/learning_recheck runs/cascade_menu/learn_start.state runs/cascade_menu/learn_yes.state runs/cascade_menu/learn_choose.state
python scripts/cascade_gym.py runs/cascade_gym_train5/latest.state runs/gym_recheck 1500
```

The pinned [FireRed learning commands](https://github.com/pret/pokefirered/blob/c75f352304d529f6ba92d4f74b9cf8b5c3810788/src/battle_script_commands.c)
explain the two yes/no prompts. Script positions and cursor addresses were
checked against the local ROM and saved prompts.

## Next work

Run an uninterrupted longer-budget LLM measurement and additional cold seeds.
Optimize fossil-room exploration and the long training/healing commute. Keep
region/final-position evidence alongside the legacy story-depth score, which
still cannot distinguish Route 4 west from east.
