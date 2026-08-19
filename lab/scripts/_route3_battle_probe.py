"""Diagnostic (throwaway): the ROUTE 3 -> ROUTE 4 wall is NOT navigation. The
planner walks 24 steps, hits a trainer battle at (17,5), and then sits
in_battle=True for the ENTIRE remaining budget (570/600 steps measured) - the
battle never resolves. Even losing would end it, so this is a hang.

Walk into that battle, then dump the real battle state every step - both
sides' active slot, HP, the move chosen - plus screenshots, which have been
the decisive diagnostic in this project before ("MANKEY fainted...(A)" was
found exactly this way).

    python scripts/_route3_battle_probe.py [battle_steps]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES
from tesserack import battle

BATTLE_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 25
OUT = Path("runs")

name_to_map = {v: k for k, v in MAP_NAMES.items()}
LEGS = [
    ("Route 1", name_to_map["ROUTE 1"], 150),
    ("Viridian City", name_to_map["VIRIDIAN CITY"], 150),
    ("Route 22", name_to_map["ROUTE 22"], 150),
    ("Route 2", name_to_map["ROUTE 2"], 150),
    ("Viridian Forest", name_to_map["VIRIDIAN FOREST"], 150),
    ("Pewter City", name_to_map["PEWTER CITY"], 400),
    ("Route 3", name_to_map["ROUTE 3"], 300),
]
ROUTE_4 = name_to_map["ROUTE 4"]

import os
# CATCH=1 matches the real run config (catch_when_rewarded defaults True).
# A hang appears ONLY with catching on, so the default-off probes missed it.
CATCH = os.environ.get("CATCH", "0") == "1"

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 20000
cfg.catch_when_rewarded = CATCH
print(f"catch_when_rewarded = {cfg.catch_when_rewarded}")
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader
st = sr.read()

for leg_name, target, budget in LEGS:
    for i in range(budget):
        if (st.map_bank, st.map_num) == target:
            break
        if h._handle_battle(st):
            st = sr.read()
        st = h._navigate_step(st, target)

print(f"on {MAP_NAMES.get((st.map_bank, st.map_num))} at "
      f"({st.player_x},{st.player_y})")

# Walk toward Route 4 exactly as the real harness does (_handle_battle first,
# then _navigate_step) and find the battle that does NOT resolve. An earlier
# run showed the battle at (14,6) finishing in 4 steps while the one at (17,5)
# consumed 570 - so "the first battle" is the wrong thing to inspect.
# A trainer with FOUR Pokemon legitimately runs tens of steps - a threshold of
# 15 flagged one of those (all four enemies already at 0 HP, battle ending, it
# resolved 4 steps later) and missed the real hang further along the route.
# The genuine hang froze for 450+ steps with zero movement, so a high
# threshold separates "long" from "stuck" cleanly.
STUCK_AFTER = int(os.environ.get("STUCK_AFTER", "60"))
run_len = 0
start_pos = None
for i in range(600):
    if st.in_battle:
        if run_len == 0:
            start_pos = (st.player_x, st.player_y)
        run_len += 1
        if run_len == STUCK_AFTER:
            print(f"\nSTUCK BATTLE at step {i}, started at pos={start_pos} "
                  f"({run_len} consecutive in-battle steps and counting)")
            break
    else:
        if run_len:
            print(f"  battle at {start_pos} resolved after {run_len} steps")
        run_len = 0
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, ROUTE_4)
else:
    print("no stuck battle found within 600 steps")
    h.emulator.close()
    sys.exit(0)


def dump(tag, s):
    p_idx = battle.active_slot(s.party)
    e_idx = battle.active_slot(s.enemy_party)
    print(f"  [{tag}] in_battle={s.in_battle} "
          f"p_idx={p_idx} e_idx={e_idx} enemy_hp={s.enemy_hp}")
    print(f"        party: "
          f"{[(m.species_name, m.level, m.current_hp) for m in s.party]}")
    if s.enemy_party:
        print(f"        enemy: "
              f"{[(m.species_name, m.level, m.current_hp) for m in s.enemy_party]}")
    else:
        print("        enemy: <empty - enemy_party did not populate>")
    if p_idx is not None and e_idx is not None:
        pm, em = s.party[p_idx], s.enemy_party[e_idx]
        try:
            mv = battle.choose_move_index(
                pm.moves, battle.species_types(pm.species_id),
                battle.species_types(em.species_id),
                attacker_level=pm.level, defender_hp=em.current_hp)
        except Exception as exc:                      # noqa: BLE001
            mv = f"<choose_move_index raised {type(exc).__name__}: {exc}>"
        print(f"        moves={pm.moves!r}")
        print(f"        -> chose move index {mv}")
    else:
        print("        -> FALLBACK: bare A press (active slot unresolved)")


def shot(name):
    """Save first, describe later - a crash in the state dump must not cost
    us the screenshot, which is the highest-value artifact here."""
    try:
        from PIL import Image
        Image.fromarray(h.emulator.screenshot()).save(OUT / f"{name}.png")
        print(f"        saved runs/{name}.png")
    except Exception as e:                            # noqa: BLE001
        print(f"        (screenshot failed: {e})")


shot("_r3_battle_start")
dump("start", st)

for i in range(BATTLE_STEPS):
    # Replay the REAL harness sequence (_handle_battle then _navigate_step),
    # not _navigate_step alone - with catching on, _handle_battle is what
    # drives attempt_catch, and the hang only appears in that configuration.
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, ROUTE_4)
    if i % 5 == 0 or not st.in_battle:
        shot(f"_r3_battle_{i:02d}")
        dump(f"step {i}", st)
    if not st.in_battle:
        print(f"\n  battle ENDED after {i + 1} steps")
        break
else:
    print(f"\n  still in battle after {BATTLE_STEPS} steps - reproduced the hang")
    shot("_r3_battle_final")

h.emulator.close()
