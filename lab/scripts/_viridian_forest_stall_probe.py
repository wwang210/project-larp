"""Diagnostic (throwaway): reproduce the EXACT live guide-bridge sequence that
stalled entering Viridian Forest from the new natural fixture
(data/firered_start_natural.state) - navigate Route 1 -> Viridian City ->
Route 22 -> Route 2 -> Viridian Forest, bypassing the LLM, with verbose
per-step logging on the final leg so a stall shows exactly where and why.

    python scripts/_viridian_forest_stall_probe.py [budget_per_leg]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES

BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 150

name_to_map = {v: k for k, v in MAP_NAMES.items()}
LEGS = [
    ("Route 1", name_to_map["ROUTE 1"]),
    ("Viridian City", name_to_map["VIRIDIAN CITY"]),
    ("Route 22", name_to_map["ROUTE 22"]),
    ("Route 2", name_to_map["ROUTE 2"]),
    ("Viridian Forest", name_to_map["VIRIDIAN FOREST"]),
]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")  # points at the natural fixture now
cfg.max_steps = 10000
cfg.catch_when_rewarded = False
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader
st = sr.read()
print(f"start: {MAP_NAMES.get((st.map_bank, st.map_num), '?')} pos=({st.player_x},{st.player_y})")

for leg_name, target in LEGS:
    verbose = (leg_name == "Viridian Forest")
    print(f"\n=== LEG: navigate to {leg_name} (target={target}, budget={BUDGET}, verbose={verbose}) ===")
    last_node = None
    reached = False
    for i in range(BUDGET):
        cur = (st.map_bank, st.map_num)
        if cur == target:
            print(f"  [{i}] REACHED {leg_name} at pos=({st.player_x},{st.player_y})")
            reached = True
            break
        pl = h._nav_planner
        region = pl._region(cur, st.player_x, st.player_y) if pl else None
        node = (cur[0], cur[1], region)
        if verbose and node != last_node:
            name = MAP_NAMES.get(cur, "?")
            fidx = pl._checkpoint_frontier_idx() if pl else "?"
            print(f"  [{i}] NEW NODE: {node}  ({name})  pos=({st.player_x},{st.player_y})"
                  f"  target_frontier_idx={fidx}")
            last_node = node
        if h._handle_battle(st):
            st = sr.read()
            if verbose:
                print(f"  [{i}] wild battle resolved, pos=({st.player_x},{st.player_y})")
        st = h._navigate_step(st, target)
        if verbose and i % 20 == 0:
            print(f"  [{i}] node={node} pos=({st.player_x},{st.player_y}) "
                  f"in_battle={st.in_battle} map={MAP_NAMES.get((st.map_bank, st.map_num), '?')}")
    else:
        print(f"  DID NOT REACH {leg_name} within {BUDGET} steps")
        print(f"  final: {MAP_NAMES.get((st.map_bank, st.map_num), '?')} pos=({st.player_x},{st.player_y})")
        break
    if not reached:
        break

h.emulator.close()
