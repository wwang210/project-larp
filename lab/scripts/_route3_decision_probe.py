"""Diagnostic (throwaway): ROUTE 3 declares a DIRECT north connection to
ROUTE 4 (verified from RAM by _route3_adjacency_probe.py), yet the planner
burns its whole budget without crossing it - the wall every multi-seed run
ends on. Log the planner's actual exit choices on Route 3 to see whether the
connection is even offered as a candidate, and if so why it is not taken.

    python scripts/_route3_decision_probe.py [steps]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES
from tesserack import frontier as F

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 25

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
ROUTE_3 = name_to_map["ROUTE 3"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 20000
cfg.catch_when_rewarded = False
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

pl = h._nav_planner
grid = pl._grid_cache.get(ROUTE_3)
bounds = pl._bounds_cache.get(ROUTE_3)
print(f"on {MAP_NAMES.get((st.map_bank, st.map_num))} at "
      f"({st.player_x},{st.player_y})")
print(f"Route 3 cached grid: {len(grid) if grid else None} tiles, "
      f"bounds={bounds}")
if grid and bounds:
    min_x, min_y, max_x, max_y = bounds
    north_row = sorted(x for (x, y) in grid if y == min_y)
    print(f"  walkable tiles ON the true north row (y={min_y}): "
          f"{len(north_row)} -> {north_row[:20]}")
    comps = pl._comp_cache.get(ROUTE_3, {})
    region = pl._region(ROUTE_3, st.player_x, st.player_y)
    mine = {t for t, c in comps.items() if c == region}
    print(f"  player's region {region}: {len(mine)} tiles")
    print(f"  of those, on the north row: "
          f"{sorted(x for (x, y) in mine if y == min_y)[:20]}")
    sizes = {}
    for t, c in comps.items():
        sizes[c] = sizes.get(c, 0) + 1
    print(f"  all region sizes: {sorted(sizes.values(), reverse=True)[:6]}")

print("\n" + "=" * 70)
print("Targeting ROUTE 4 with decision logging")
print("=" * 70)

orig_choose = pl._choose_goals


def logged_choose(node, exits, walkable, region_tiles, player_pos):
    target = pl._forward_target()
    seen = pl._seen_maps()
    print(f"\n--- node={node} ({MAP_NAMES.get(node[:2],'?')}) pos={player_pos} "
          f"target={MAP_NAMES.get(target,'?')}  region_tiles={len(region_tiles)}")
    if not exits:
        print("    *** NO EXITS OFFERED ***")
    for eid, tiles, dmap in exits:
        tried = (node, eid) in pl._exit_dest
        d = F.bfs_distance(walkable, player_pos, tiles)
        print(f"    exit {eid} dmap={dmap} ({MAP_NAMES.get(dmap,'?')}) "
              f"tried={tried} dist={d} ntiles={len(tiles)}")
    out = orig_choose(node, exits, walkable, region_tiles, player_pos)
    print(f"    CHOSEN: {[eid for eid, _ in out][:3]}")
    return out


pl._choose_goals = logged_choose

for i in range(STEPS):
    cur = (st.map_bank, st.map_num)
    if cur == ROUTE_4:
        print(f"\n[{i}] REACHED ROUTE 4")
        break
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, ROUTE_4)

print(f"\nfinal: {MAP_NAMES.get((st.map_bank, st.map_num),'?')} "
      f"({st.player_x},{st.player_y})")
h.emulator.close()
