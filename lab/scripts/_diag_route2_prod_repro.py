"""Follow-up: the full 4-seed shared-cache PRODUCTION validation (post
f19b355/0a9d435/fb169da) still shows 3/4 seeds stuck at ROUTE 22, unable to
reach ROUTE 2, across two full 600-step navigate tasks (1200 steps) - a
DIFFERENT approach vector than the earlier Pallet Town repro (which walked
boot->Route2 directly; this instead goes Route1->Viridian->Route22->Route2,
matching what the real LLM-driven run actually does). Loads the REAL
production cache (data/planner_graph_cache.json, as left by the actual
4-seed run) and repeats the identical walk with per-step action/blocked_here
instrumentation, verbose from Route 22 onward, to find out whether this is
a genuine new stuck point or just needs a bigger budget than 1200 steps.

    python scripts/_diag_route2_prod_repro.py [steps]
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
ROUTE2 = name_to_map["ROUTE 2"]
ROUTE22 = name_to_map["ROUTE 22"]
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2500

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 20000
random.seed(0)
np.random.seed(0)
h = Harness(cfg, enable_server=False)
p = FrontierPlanner()
loaded = p.load_cache(CACHE_PATH)
print(f"load_cache() returned: {loaded} (from {CACHE_PATH})")
h._nav_planner = p
sr = h.state_reader
st = sr.read()

past_route22 = False
for i in range(STEPS):
    cur = (st.map_bank, st.map_num)
    if cur == ROUTE2:
        print(f"[{i:4d}] REACHED ROUTE 2")
        break
    if cur == ROUTE22:
        past_route22 = True
    pos_before = (st.player_x, st.player_y)
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, ROUTE2)
    pos_after = (st.player_x, st.player_y)
    action = p._prev[2] if p._prev else None
    step_through = p._prev[3] if p._prev else None
    node = p._cur_node
    blocked_here = sorted((x, y, a) for (b, n, x, y, a) in p._blocked
                           if (b, n) == cur)
    verbose = past_route22 and (pos_before == pos_after or i % 25 == 0)
    if verbose:
        print(f"[{i:4d}] {MAP_NAMES.get(cur,'?'):20s} {pos_before}->{pos_after} "
              f"action={action!r} step_through={step_through} node={node} "
              f"blocked_here={blocked_here}")
    elif i % 100 == 0:
        print(f"[{i:4d}] {MAP_NAMES.get(cur,'?'):20s} {pos_before}->{pos_after}")
else:
    print(f"DID NOT REACH within {STEPS} steps")
h.emulator.close()
