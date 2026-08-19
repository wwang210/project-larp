"""Diagnostic (throwaway): the planner paths toward ROUTE 4 correctly from
ROUTE 3 (verified by _route3_decision_probe.py - the connection is offered,
chosen every step, and its distance falls ~1 tile/step). So the repeated
full-budget failures are about what CONSUMES the budget, not about routing.

Route 3 is trainer-dense, and a trainer battle costs many navigate steps
(one turn per step, plus animations). This measures where the budget actually
goes: steps spent walking vs steps spent in battle.

    python scripts/_route3_budget_probe.py [budget]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES

BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 600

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
# Catching defaults to ON in the real config, and the probes had been forcing
# it OFF - so they never exercised the catch path at all. That matters now
# that attempt_catch actually throws balls instead of silently fleeing:
# a catch attempt is ~3000 frames, orders of magnitude above a walking step.
# CATCH=1 reproduces the real run's configuration.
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
      f"({st.player_x},{st.player_y})\n")
print(f"=== ROUTE 3 -> ROUTE 4, budget {BUDGET}: where does the budget go? ===")

in_battle_steps = 0
wild_handled = 0
moved_steps = 0
last_pos = (st.player_x, st.player_y)
for i in range(BUDGET):
    cur = (st.map_bank, st.map_num)
    if cur == ROUTE_4:
        print(f"\n[{i}] REACHED ROUTE 4  "
              f"(battle steps {in_battle_steps}, walking steps {moved_steps})")
        break
    if st.in_battle:
        in_battle_steps += 1
    if h._handle_battle(st):
        wild_handled += 1
        st = sr.read()
    st = h._navigate_step(st, ROUTE_4)
    if (st.player_x, st.player_y) != last_pos:
        moved_steps += 1
        last_pos = (st.player_x, st.player_y)
    if i % 50 == 0:
        print(f"  [{i:3d}] pos=({st.player_x},{st.player_y}) "
              f"map={MAP_NAMES.get((st.map_bank,st.map_num),'?')} "
              f"in_battle={st.in_battle} | battle_steps={in_battle_steps} "
              f"walk_steps={moved_steps} wild={wild_handled}")
else:
    print(f"\nDID NOT REACH within {BUDGET}")
    print(f"  final: {MAP_NAMES.get((st.map_bank,st.map_num),'?')} "
          f"({st.player_x},{st.player_y})")
    print(f"  steps spent IN BATTLE : {in_battle_steps}")
    print(f"  steps that MOVED      : {moved_steps}")
    print(f"  wild encounters       : {wild_handled}")
    print(f"  unaccounted (dialog/menus/blocked): "
          f"{BUDGET - in_battle_steps - moved_steps}")

h.emulator.close()
