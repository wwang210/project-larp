"""Diagnostic (throwaway): from inside Viridian Forest (reached the live way,
via Route 1 -> Viridian City -> Route 22 -> Route 2 -> Viridian Forest),
target Pewter City directly and see whether a 150-step task budget is simply
too tight for the real multi-hop, battle-heavy route, or whether the planner
is genuinely stuck/looping.

    python scripts/_pewter_from_forest_probe.py [budget]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES

BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 400

name_to_map = {v: k for k, v in MAP_NAMES.items()}
LEGS = [
    ("Route 1", name_to_map["ROUTE 1"]),
    ("Viridian City", name_to_map["VIRIDIAN CITY"]),
    ("Route 22", name_to_map["ROUTE 22"]),
    ("Route 2", name_to_map["ROUTE 2"]),
    ("Viridian Forest", name_to_map["VIRIDIAN FOREST"]),
]
PEWTER = name_to_map["PEWTER CITY"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 10000
cfg.catch_when_rewarded = False
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader
st = sr.read()

for leg_name, target in LEGS:
    for i in range(150):
        if (st.map_bank, st.map_num) == target:
            print(f"reached {leg_name} in {i} steps")
            break
        if h._handle_battle(st):
            st = sr.read()
        st = h._navigate_step(st, target)
    else:
        print(f"FAILED to reach {leg_name}; aborting")
        h.emulator.close()
        sys.exit(1)

print(f"\n=== Now targeting PEWTER CITY directly, budget={BUDGET} ===")
last_map = None
battles = 0
for i in range(BUDGET):
    cur = (st.map_bank, st.map_num)
    if cur == PEWTER:
        print(f"[{i}] REACHED PEWTER CITY pos=({st.player_x},{st.player_y})")
        break
    if cur != last_map:
        print(f"[{i}] NEW MAP: {MAP_NAMES.get(cur,'?')} pos=({st.player_x},{st.player_y})")
        last_map = cur
    if h._handle_battle(st):
        battles += 1
        st = sr.read()
    st = h._navigate_step(st, PEWTER)
    if i % 25 == 0:
        print(f"    [{i}] map={MAP_NAMES.get(cur,'?')} pos=({st.player_x},{st.player_y}) "
              f"in_battle={st.in_battle} wild_battles_so_far={battles}")
else:
    print(f"\nDID NOT REACH within {BUDGET} steps")
    print(f"final: {MAP_NAMES.get((st.map_bank, st.map_num), '?')} "
          f"pos=({st.player_x},{st.player_y})  wild_battles={battles}")

h.emulator.close()
