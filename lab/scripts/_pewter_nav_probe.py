"""Diagnostic (throwaway): drive the FrontierPlanner directly toward Pewter
City from the real save-state, bypassing the LLM/task cycle entirely, printing
the planner's internal (node, chosen exit, priority, action) every step so a
stall shows exactly where and why - not just "it didn't arrive".

    python scripts/_pewter_nav_probe.py [steps]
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

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 700

name_to_map = {v: k for k, v in MAP_NAMES.items()}
PEWTER = name_to_map["PEWTER CITY"]
FOREST = name_to_map["VIRIDIAN FOREST"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")   # same frame timing as the real guide-bridge runs
cfg.max_steps = STEPS
cfg.catch_when_rewarded = False
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader

# Faithfully reproduce the live guide-bridge's ACTUAL sequence: task 1 targets
# the forest and completes the instant its map is touched (matching
# _explicit_target's own clear-on-arrival rule), THEN task 2 re-targets
# Pewter - not a single uninterrupted Pewter target from the start. This is
# what was actually failing live; a direct-shot probe reaching Pewter fast
# does not by itself prove this sequence is fixed too.
last_node = None
st = sr.read()
target = FOREST
task = "navigate: Viridian Forest"
for i in range(STEPS):
    cur = (st.map_bank, st.map_num)
    if cur == FOREST and target == FOREST:
        print(f"[{i}] task 1 COMPLETE (touched Viridian Forest) - switching target to Pewter")
        target = PEWTER
        task = "navigate: Pewter City"
    if cur == PEWTER:
        print(f"[{i}] REACHED PEWTER"); break
    pl = h._nav_planner  # lazily created inside _navigate_step; None until first call
    region = pl._region(cur, st.player_x, st.player_y) if pl else None
    node = (cur[0], cur[1], region)
    if node != last_node:
        name = MAP_NAMES.get(cur, "?")
        fidx = pl._checkpoint_frontier_idx() if pl else "?"
        print(f"[{i}] NEW NODE: {node}  ({name})  pos=({st.player_x},{st.player_y})"
              f"  target_frontier_idx={fidx}  task={task}")
        last_node = node
    # Match _execute_task_step's REAL sequence: a wild encounter is fled/caught
    # by _handle_battle BEFORE _navigate_step ever runs - _navigate_step's own
    # in_battle branch assumes it is only ever a trainer battle (which cannot
    # be fled). Skipping this step, as an earlier version of this probe did,
    # sent wild encounters into the trainer-battle path and produced a false
    # "stuck in battle for 500+ steps" artifact that was never a live bug.
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, target)
    if i % 50 == 0:
        print(f"[{i}] node={node} pos=({st.player_x},{st.player_y}) in_battle={st.in_battle} task={task}")
else:
    print(f"did not reach Pewter within {STEPS} steps")
    print(f"final: {MAP_NAMES.get((st.map_bank, st.map_num), '?')} "
          f"pos=({st.player_x},{st.player_y})")

h.emulator.close()
