"""Diagnostic (throwaway): reproduce the Pewter-City freeze found by
_mtmoon_nav_probe.py (targeting Route 3, the planner gets stuck at a fixed
position inside Pewter forever) and dump fine-grained per-step detail once it
happens: chosen exits/priorities, the action returned, and whether it's a
"no valid action" deadlock vs a dialog/battle stall.

    python scripts/_pewter_stuck_probe.py [steps]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 700

name_to_map = {v: k for k, v in MAP_NAMES.items()}
FOREST = name_to_map["VIRIDIAN FOREST"]
PEWTER = name_to_map["PEWTER CITY"]
ROUTE3 = name_to_map["ROUTE 3"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = STEPS
cfg.catch_when_rewarded = False
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader

legs = [(FOREST, "navigate: Viridian Forest"),
        (PEWTER, "navigate: Pewter City"),
        (ROUTE3, "navigate: Route 3")]
leg_idx = 0
target, task = legs[0]

st = sr.read()
for i in range(STEPS):
    cur = (st.map_bank, st.map_num)
    if cur == target:
        leg_idx += 1
        if leg_idx >= len(legs):
            print(f"[{i}] REACHED ROUTE 3"); break
        target, task = legs[leg_idx]
        print(f"[{i}] leg COMPLETE - switching target to {MAP_NAMES.get(target)}")

    if task == "navigate: Route 3":
        pl = h._nav_planner
        px, py = st.player_x, st.player_y
        region = pl._region(cur, px, py)
        node = (cur[0], cur[1], region)
        warps = sr.read_warps()
        conns = sr.read_connections()
        walkable = pl._grid_cache.get(cur)
        region_tiles = ({t for t, c in pl._comp_cache[cur].items() if c == region}
                        if walkable is not None and region is not None else None)
        exits = pl._reachable_exits(region_tiles, walkable, warps, conns) if region_tiles is not None else []
        goals = pl._choose_goals(node, exits, walkable, region_tiles, (px, py)) if region_tiles is not None else []
        print(f"[{i}] pos=({px},{py}) region={region} in_battle={st.in_battle} "
              f"n_exits={len(exits)} n_warps={len(warps)} n_conns={len(conns)}")
        if i % 20 == 0 or i < 10:
            print(f"       exits={exits}")
            print(f"       goals(ordered)={[(eid, len(g) if g else 0) for eid, g in goals]}")

    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, target)
else:
    print(f"did not reach Route 3 within {STEPS} steps")
    print(f"final: {MAP_NAMES.get((st.map_bank, st.map_num), '?')} "
          f"pos=({st.player_x},{st.player_y})")

h.emulator.close()
