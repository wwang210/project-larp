"""Diagnostic (throwaway): drive the FrontierPlanner directly toward Mt Moon
from the real save-state, through the same multi-task target-switch sequence
a real guide-bridge run uses (Forest -> Pewter -> Route 3 -> Mt Moon), printing
the planner's internal (node, action) every step so a stall shows exactly
where and why. Follows the same battle_stress_run.py finding this session: the
planner reaches Route 3 by ~step 120 and then goes nowhere for thousands of
steps - this probe isolates WHY.

    python scripts/_mtmoon_nav_probe.py [steps]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1500

name_to_map = {v: k for k, v in MAP_NAMES.items()}
FOREST = name_to_map["VIRIDIAN FOREST"]
PEWTER = name_to_map["PEWTER CITY"]
ROUTE3 = name_to_map["ROUTE 3"]
MTMOON = name_to_map["MT MOON 1F"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = STEPS
cfg.catch_when_rewarded = False
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader

# Simulates the guide-bridge's realistic multi-task chain: each leg's target
# clears the instant its map is touched (matching FrontierPlanner's own
# _explicit_target clear-on-arrival rule), then the next leg begins.
legs = [(FOREST, "navigate: Viridian Forest"),
        (PEWTER, "navigate: Pewter City"),
        (ROUTE3, "navigate: Route 3"),
        (MTMOON, "navigate: Mt Moon")]
leg_idx = 0
target, task = legs[0]

last_node = None
st = sr.read()
for i in range(STEPS):
    cur = (st.map_bank, st.map_num)
    if cur == target:
        leg_idx += 1
        if leg_idx >= len(legs):
            print(f"[{i}] REACHED MT MOON"); break
        target, task = legs[leg_idx]
        print(f"[{i}] leg COMPLETE - switching target to {MAP_NAMES.get(target)}")
    pl = h._nav_planner
    region = pl._region(cur, st.player_x, st.player_y) if pl else None
    node = (cur[0], cur[1], region)
    if node != last_node:
        name = MAP_NAMES.get(cur, "?")
        fidx = pl._checkpoint_frontier_idx() if pl else "?"
        print(f"[{i}] NEW NODE: {node}  ({name})  pos=({st.player_x},{st.player_y})"
              f"  target_frontier_idx={fidx}  task={task}")
        last_node = node
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, target)
    if i % 100 == 0:
        print(f"[{i}] node={node} pos=({st.player_x},{st.player_y}) in_battle={st.in_battle} task={task}")
else:
    print(f"did not reach Mt Moon within {STEPS} steps")
    print(f"final: {MAP_NAMES.get((st.map_bank, st.map_num), '?')} "
          f"pos=({st.player_x},{st.player_y})  leg={task}")

h.emulator.close()
