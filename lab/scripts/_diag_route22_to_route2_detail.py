"""Answers a direct question: when navigate: Route 2 fails its 600-step
budget from Route 22 (despite a KNOWN 2-hop route existing in _adj, via
Viridian City), what is the planner actually DOING for those 600 steps -
exploring genuinely new, potentially-useful territory that it eventually
would abandon in favor of the known route, or something that never
converges at all? Walks the SAME quick path production takes (Route1 ->
Viridian City -> Route 22), THEN sets target=Route 2 and runs for exactly
600 steps with FULL per-step position/map logging - not just every-25-steps
sampling - to see the real shape of what happens.

    python scripts/_diag_route22_to_route2_detail.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.frontier import FrontierPlanner
from tesserack.state import MAP_NAMES

CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "planner_graph_cache.json"
name_to_map = {v: k for k, v in MAP_NAMES.items()}
ROUTE1 = name_to_map["ROUTE 1"]
VIRIDIAN = name_to_map["VIRIDIAN CITY"]
ROUTE22 = name_to_map["ROUTE 22"]
ROUTE2 = name_to_map["ROUTE 2"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 20000
random.seed(42)
np.random.seed(42)
h = Harness(cfg, enable_server=False)
p = FrontierPlanner()
loaded = p.load_cache(CACHE_PATH)
print(f"load_cache() returned: {loaded}")
h._nav_planner = p
sr = h.state_reader
st = sr.read()

# Quick legs to Route 22, matching production's own task sequence exactly
# (each leg is a direct single-hop target, so this should be fast).
for leg_name, target, budget in [("Route 1", ROUTE1, 300),
                                  ("Viridian City", VIRIDIAN, 150),
                                  ("Route 22", ROUTE22, 150)]:
    for i in range(budget):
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

print(f"\nAt Route 22: node={p._cur_node}, has_known_route(ROUTE2)={p.has_known_route(*ROUTE2)}")
print("=" * 70)
print("NOW: navigate: Route 2, full per-step detail for 600 steps")
print("=" * 70)

visited_maps_this_leg = []
last_map = None
for i in range(600):
    cur = (st.map_bank, st.map_num)
    if cur == ROUTE2:
        print(f"[{i:4d}] REACHED ROUTE 2")
        break
    if cur != last_map:
        mapname = MAP_NAMES.get(cur, "?")
        visited_maps_this_leg.append((i, mapname))
        print(f"[{i:4d}] *** NEW MAP: {mapname} {(st.player_x, st.player_y)}")
        last_map = cur
    pos_before = (st.player_x, st.player_y)
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, ROUTE2)
    pos_after = (st.player_x, st.player_y)
    action = p._prev[2] if p._prev else None
    step_through = p._prev[3] if p._prev else None
    if pos_before == pos_after:
        print(f"[{i:4d}] STILL at {pos_before} action={action!r} step_through={step_through}")
else:
    print(f"\nDID NOT REACH within 600 steps")
    print(f"final: {MAP_NAMES.get((st.map_bank,st.map_num),'?')} ({st.player_x},{st.player_y})")

print("\nMaps visited this leg, in order:")
for i, m in visited_maps_this_leg:
    print(f"  [{i:4d}] {m}")
h.emulator.close()
