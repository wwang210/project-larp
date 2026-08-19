"""Diagnostic (throwaway): is the whole-map walkable grid cached on ARRIVAL
(possibly mid-warp-transition, before VMap finished streaming the new map)
and then trusted for the rest of the run?

Reaches Viridian Forest, dumps what the planner cached for it, then re-reads
read_walkable_grid() fresh several times over the following frames and
compares. If the cached grid is much smaller / has more components than a
settled read, the planner has been navigating a partial map.

    python scripts/_forest_grid_freshness_probe.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES
from tesserack.frontier import connected_components

name_to_map = {v: k for k, v in MAP_NAMES.items()}
LEGS = [
    ("Route 1", name_to_map["ROUTE 1"]),
    ("Viridian City", name_to_map["VIRIDIAN CITY"]),
    ("Route 22", name_to_map["ROUTE 22"]),
    ("Route 2", name_to_map["ROUTE 2"]),
    ("Viridian Forest", name_to_map["VIRIDIAN FOREST"]),
]
FOREST = name_to_map["VIRIDIAN FOREST"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 10000
cfg.catch_when_rewarded = False
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader
st = sr.read()

for leg_name, target in LEGS:
    for i in range(150):
        if (st.map_bank, st.map_num) == target:
            break
        if h._handle_battle(st):
            st = sr.read()
        st = h._navigate_step(st, target)

print(f"in {MAP_NAMES.get((st.map_bank, st.map_num))} at "
      f"({st.player_x},{st.player_y})")

pl = h._nav_planner
cached = pl._grid_cache.get(FOREST)
if cached is None:
    print("NOTE: planner has not cached the forest grid yet (leg ended on arrival)")
else:
    comps = pl._comp_cache.get(FOREST, {})
    sizes = {}
    for tile, cid in comps.items():
        sizes[cid] = sizes.get(cid, 0) + 1
    print(f"\nCACHED forest grid: {len(cached)} walkable tiles, "
          f"{len(set(comps.values()))} components")
    print(f"  component sizes (top 5): "
          f"{sorted(sizes.values(), reverse=True)[:5]}")
    print(f"  player's component id: {pl._region(FOREST, st.player_x, st.player_y)}")
    print(f"  bounds cached: {pl._bounds_cache.get(FOREST)}")

# Now re-read fresh, several times, letting frames pass between reads.
for label, extra in (("immediately", 0), ("+30 frames", 30),
                     ("+120 frames", 120), ("+300 frames", 300)):
    if extra:
        h.emulator.step(extra)
    g = sr.read_walkable_grid()
    if not g:
        print(f"\nFRESH read {label}: read_walkable_grid() returned None")
        continue
    wk, xs, ys = g
    comps = connected_components(frozenset(wk))
    sizes = {}
    for tile, cid in comps.items():
        sizes[cid] = sizes.get(cid, 0) + 1
    print(f"\nFRESH read {label}: {len(wk)} walkable tiles, xsize={xs} ysize={ys}, "
          f"{len(set(comps.values()))} components")
    print(f"  component sizes (top 5): {sorted(sizes.values(), reverse=True)[:5]}")

# What warps does the forest actually declare?
warps = sr.read_warps()
print(f"\nforest warps from RAM ({len(warps)}):")
for b, n, wx, wy in warps:
    print(f"   -> {MAP_NAMES.get((b,n),'?')} at tile ({wx},{wy})")

h.emulator.close()
