# Evolution-scene freeze — 2026-09-21

Seeds 7 and 42 of the Badge-3 re-measurement (`runs/badge3_remeasure_20260921`,
HEAD 8dd3901) froze on "Huh? CHARMANDER stopped evolving!" for 11,588 and
13,083 steps. No Charmander evolved on any seed (L17/L17/L18).

## Cause
The evolution scene keeps `gMain.inBattle` set with every enemy at 0 HP, so the
stale-flag watchdog drained it with B. Held B during
`EVOSTATE_WAIT_CYCLE_MON_SPRITE` is the in-game cancel
(pokefirered c75f352 `src/evolution_scene.c:653`). Navigation then pressed only
directions at the cancel message, which the scene ignores.

## RAM (read-only, identical on both frozen saves)
- `gMain.callback2` (0x030030F4) = 0x080CE711 in the scene; battle 0x08011101,
  overworld 0x080565B5 (`probe_cb2.py`).
- Evolution task in `gTasks` at 0x03005090 (stride 0x28), func 0x080CE8DD,
  data `(15, 4, 5, 129, 1, 0, 0, 0, 0, 1, ...)` = TRY_LEARN_MOVE, Charmander ->
  Charmeleon, stopped (`probe_task.py`).
- From the frozen saves, 20 direction presses change nothing; one A exits to
  the overworld with inBattle cleared (`probe_release.py`).

## Fix
`Emulator.advance_evolution_scene` presses A, except B at "Delete a move?"
(then A at "Stop learning?"), so it never cancels and never forgets a move.
`Harness._evolution_step` runs before every path that can press B.

## Live verification (`scripts/cascade_probe.py`)
- Grimer capture `runs/b2f7_captured_20260912` replay, 250 steps:
  `control7.log` (old code) ends CHARMANDER L16; `fixed7.log` CHARMELEON L16.
  `before_after.png`: control evolving -> overworld; fixed evolving -> evolved.
- Frozen saves, 60 steps: `frozen7.log`, `frozen42.log` leave the scene within
  10 steps; seed 42 reaches ROUTE 4 POKEMON CENTER by step 33.

Tests: 188/188 regression, 44/44 unittest (10 new, `tests/test_evolution_scene.py`).
