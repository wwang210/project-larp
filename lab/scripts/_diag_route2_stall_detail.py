"""Follow-up to _diag_route2_poison_repro.py: that repro showed PHASE2
(poisoned) permanently stuck at PALLET TOWN (3, 19), a tile that is NOT any
of the node's listed exit goal tiles - meaning this is NOT the exit-crossing
bug fixed in f19b355 (that bug only fires once arrived ON a goal tile). This
reuses the cache _diag_route2_poison_repro.py already saved (no need to
redo the full boot->Route 2 walk) and logs the exact ACTION chosen each step
plus which exit _choose_goals is currently pursuing, to find out whether the
same action repeats (a stall-detector gap) or different actions are all
individually failing (a different obstacle, e.g. a stale/wrong goal tile).

    python scripts/_diag_route2_stall_detail.py [start_step] [steps]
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

CACHE_PATH = Path(__file__).resolve().parent.parent / "runs" / "_diag" / "repro_route2_cache.json"
name_to_map = {v: k for k, v in MAP_NAMES.items()}
ROUTE2 = name_to_map["ROUTE 2"]
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1600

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

last_pos = None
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
    print(f"DID NOT REACH within {STEPS} steps")
h.emulator.close()
