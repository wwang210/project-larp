"""Diagnostic: a FIFTH hung battle, on MT MOON B 2F. Budget-accounting says
hung menu, not routing - 515 of 600 steps in battle against 74 walking, frozen
at one tile after correctly traversing 1F -> B1F -> B2F.

Dump the real battle state and screenshot it. Screenshots have identified
every menu hang in this project so far (the RUN cursor, the two-column party
screen); RAM alone did not.

    python scripts/_mtmoon_battle_probe.py [battle_steps]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES
from tesserack import battle

BATTLE_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
STUCK_AFTER = int(os.environ.get("STUCK_AFTER", "40"))
OUT = Path("runs")

name_to_map = {v: k for k, v in MAP_NAMES.items()}
LEGS = [
    ("Route 1", name_to_map["ROUTE 1"], 150),
    ("Viridian City", name_to_map["VIRIDIAN CITY"], 150),
    ("Route 22", name_to_map["ROUTE 22"], 150),
    ("Route 2", name_to_map["ROUTE 2"], 150),
    ("Viridian Forest", name_to_map["VIRIDIAN FOREST"], 200),
    ("Pewter City", name_to_map["PEWTER CITY"], 400),
    ("Route 3", name_to_map["ROUTE 3"], 300),
    ("Route 4", name_to_map["ROUTE 4"], 400),
    ("Mt Moon 1F", name_to_map["MT MOON 1F"], 200),
]
CERULEAN = name_to_map["CERULEAN CITY"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 20000
cfg.catch_when_rewarded = True
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader
st = sr.read()

for _n, target, budget in LEGS:
    for _ in range(budget):
        if (st.map_bank, st.map_num) == target:
            break
        if h._handle_battle(st):
            st = sr.read()
        st = h._navigate_step(st, target)
print(f"at {MAP_NAMES.get((st.map_bank, st.map_num))} "
      f"({st.player_x},{st.player_y})")


def shot(name):
    try:
        from PIL import Image
        Image.fromarray(h.emulator.screenshot()).save(OUT / f"{name}.png")
        print(f"        saved runs/{name}.png")
    except Exception as e:                              # noqa: BLE001
        print(f"        (screenshot failed: {e})")


def dump(tag, s):
    p_idx = battle.active_slot(s.party)
    e_idx = battle.active_slot(s.enemy_party)
    print(f"  [{tag}] in_battle={s.in_battle} p_idx={p_idx} e_idx={e_idx}")
    print(f"        party: {[(m.species_name, m.level, m.current_hp) for m in s.party]}")
    print(f"        enemy: {[(m.species_name, m.level, m.current_hp) for m in s.enemy_party]}")
    if p_idx is not None and e_idx is not None:
        pm, em = s.party[p_idx], s.enemy_party[e_idx]
        try:
            mv = battle.choose_move_index(
                pm.moves, battle.species_types(pm.species_id),
                battle.species_types(em.species_id),
                attacker_level=pm.level, defender_hp=em.current_hp)
        except Exception as exc:                        # noqa: BLE001
            mv = f"<raised {type(exc).__name__}>"
        print(f"        moves={pm.moves!r} -> chose {mv}")
    else:
        print("        -> FALLBACK: bare A press (active slot unresolved)")


run_len = 0
start_pos = None
for i in range(600):
    if st.in_battle:
        if run_len == 0:
            start_pos = (st.map_bank, st.map_num, st.player_x, st.player_y)
        run_len += 1
        if run_len == STUCK_AFTER:
            print(f"\nSTUCK BATTLE at step {i}, from {start_pos} "
                  f"({run_len} consecutive in-battle steps)")
            break
    else:
        if run_len:
            print(f"  battle at {start_pos} resolved after {run_len} steps")
        run_len = 0
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, CERULEAN)
else:
    print("no stuck battle found")
    h.emulator.close(); sys.exit(0)

shot("_mtmoon_stuck_start")
dump("start", st)
for i in range(BATTLE_STEPS):
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, CERULEAN)
    if i % 5 == 0 or not st.in_battle:
        shot(f"_mtmoon_stuck_{i:02d}")
        dump(f"step {i}", st)
    if not st.in_battle:
        print(f"\n  battle ENDED after {i + 1} steps")
        break
else:
    print(f"\n  still stuck after {BATTLE_STEPS} steps")
    shot("_mtmoon_stuck_final")

h.emulator.close()
