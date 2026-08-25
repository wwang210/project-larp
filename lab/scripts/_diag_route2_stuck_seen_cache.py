"""Diagnostic: the 2026-08-24 warm-cache 4-seed measurement showed EVERY
seed's `navigate: Route 2` task getting budget=600 (NOT the doubled 1200
from has_visited_map()), meaning the cache already has Route 2's grid
cached - yet the task fails its FULL 600-step budget on every single
attempt, including 4 consecutive retries for one seed (2400+ steps total,
never succeeding). That's not "slow, needs more budget" (which is what
has_visited_map() was built to detect) - it's a genuinely different
symptom: the TARGET map is known, but no WORKING PATH from the current
position to it apparently is. Loads the real production cache and drives
navigate: Route 2 directly from a fresh boot, with per-step action-level
logging once inside Route 22 or Viridian City, to find the exact mechanism.

    python scripts/_diag_route2_stuck_seen_cache.py [steps]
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
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 20000
random.seed(0)
np.random.seed(0)
h = Harness(cfg, enable_server=False)
p = FrontierPlanner()
loaded = p.load_cache(CACHE_PATH)
print(f"load_cache() returned: {loaded} (from {CACHE_PATH})")
print(f"has_visited_map(ROUTE2) = {p.has_visited_map(*ROUTE2)}")
h._nav_planner = p
sr = h.state_reader
st = sr.read()

for i in range(STEPS):
    cur = (st.map_bank, st.map_num)
    if cur == ROUTE2:
        print(f"[{i:4d}] REACHED ROUTE 2")
        break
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
    if pos_before == pos_after or i % 25 == 0:
        print(f"[{i:4d}] {MAP_NAMES.get(cur,'?'):20s} {pos_before}->{pos_after} "
              f"action={action!r} step_through={step_through} node={node} "
              f"blocked_here={blocked_here}")
else:
    print(f"\nDID NOT REACH within {STEPS} steps")
    print(f"  final: {MAP_NAMES.get((st.map_bank,st.map_num),'?')} ({st.player_x},{st.player_y})")
h.emulator.close()
