"""Diagnostic: the 2026-08-23 warm-cache 4-seed measurement showed 3/4 seeds
(7, 1000, 2024) making the CORRECT decision (navigate: Pewter City straight
from Viridian Forest) and then failing the 600-step budget THREE times in a
row (1800 steps total) - a leg that historically takes ~200 steps
(41515d1's fix reached it in 194). Not the LLM wrong-world-model bug (that
one loops back through already-visited maps first; this doesn't). Loads the
REAL production cache and drives navigate: Pewter City directly from a fresh
boot, with per-step action-level logging once inside Viridian Forest, to
find out whether this is a genuine new stuck point or budget-insufficient
exploration (moved >> battle, matching the project's own established
diagnostic split).

    python scripts/_diag_forest_pewter_repro.py [steps]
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
PEWTER = name_to_map["PEWTER CITY"]
FOREST = name_to_map["VIRIDIAN FOREST"]
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2200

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

in_battle_steps = 0
moved_steps = 0
last_pos = None
past_forest = False
for i in range(STEPS):
    cur = (st.map_bank, st.map_num)
    if cur == PEWTER:
        print(f"\n[{i:4d}] REACHED PEWTER CITY  (battle={in_battle_steps} moved={moved_steps})")
        break
    if cur == FOREST:
        past_forest = True
    pos_before = (st.player_x, st.player_y)
    if st.in_battle:
        in_battle_steps += 1
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, PEWTER)
    pos_after = (st.player_x, st.player_y)
    if pos_before != pos_after:
        moved_steps += 1
    action = p._prev[2] if p._prev else None
    step_through = p._prev[3] if p._prev else None
    node = p._cur_node
    blocked_here = sorted((x, y, a) for (b, n, x, y, a) in p._blocked
                           if (b, n) == cur)
    verbose = pos_before == pos_after or i % 25 == 0
    if verbose:
        print(f"[{i:4d}] {MAP_NAMES.get(cur,'?'):20s} {pos_before}->{pos_after} "
              f"action={action!r} step_through={step_through} node={node} "
              f"blocked_here={blocked_here} battle={in_battle_steps} moved={moved_steps}")
    elif i % 100 == 0:
        print(f"[{i:4d}] {MAP_NAMES.get(cur,'?'):20s} {pos_before}->{pos_after}")
else:
    print(f"\nDID NOT REACH within {STEPS} steps")
    print(f"  final: {MAP_NAMES.get((st.map_bank,st.map_num),'?')} ({st.player_x},{st.player_y})")
    print(f"  steps IN BATTLE : {in_battle_steps}")
    print(f"  steps that MOVED: {moved_steps}")
    print("\n  battle >> moved  => a hung menu")
    print("  moved >> battle  => a real routing/exploration gap")
h.emulator.close()
