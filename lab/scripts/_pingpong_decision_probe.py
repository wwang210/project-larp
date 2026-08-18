"""Diagnostic (throwaway): walk to Route 2 the way the live guide-bridge does,
then log the FrontierPlanner's actual per-step decision (every candidate exit
with its priority, tried-flag, distance, and what got chosen) while it
ping-pongs between Route 2 and Viridian City - so the cause is observed, not
inferred from reading _choose_goals.

    python scripts/_pingpong_decision_probe.py [forest_steps]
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

FOREST_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 12

name_to_map = {v: k for k, v in MAP_NAMES.items()}
LEGS = [
    ("Route 1", name_to_map["ROUTE 1"]),
    ("Viridian City", name_to_map["VIRIDIAN CITY"]),
    ("Route 22", name_to_map["ROUTE 22"]),
    ("Route 2", name_to_map["ROUTE 2"]),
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
            print(f"reached {leg_name} in {i} steps")
            break
        if h._handle_battle(st):
            st = sr.read()
        st = h._navigate_step(st, target)
    else:
        print(f"FAILED to reach {leg_name}; aborting probe")
        h.emulator.close()
        sys.exit(1)

print("\n" + "=" * 70)
print("Now targeting VIRIDIAN FOREST with full decision logging")
print("=" * 70)

pl = h._nav_planner
orig_choose = pl._choose_goals


def logged_choose(node, exits, walkable, region_tiles, player_pos):
    target = pl._forward_target()
    seen = pl._seen_maps()
    print(f"\n--- node={node} pos={player_pos} target={target} "
          f"(forest={FOREST}) frontier_idx={pl._checkpoint_frontier_idx()}")
    for eid, tiles, dmap in exits:
        tried = (node, eid) in pl._exit_dest
        d = F.bfs_distance(walkable, player_pos, tiles)
        print(f"    exit {eid}  dmap={dmap} ({MAP_NAMES.get(dmap,'?')})  "
              f"tried={tried}  unseen={dmap not in seen}  dist={d}  ntiles={len(tiles)}")
    print(f"    _route_toward_target_map -> {pl._route_toward_target_map(node, target)}")
    print(f"    _route_to_untried        -> {pl._route_to_untried(node)}")
    out = orig_choose(node, exits, walkable, region_tiles, player_pos)
    print(f"    CHOSEN ORDER: {[eid for eid, _ in out][:4]}")
    return out


pl._choose_goals = logged_choose

for i in range(FOREST_STEPS):
    cur = (st.map_bank, st.map_num)
    if cur == FOREST:
        print(f"\n[{i}] REACHED VIRIDIAN FOREST")
        break
    print(f"\n[step {i}] map={MAP_NAMES.get(cur,'?')} pos=({st.player_x},{st.player_y})")
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, FOREST)

print(f"\nfinal: {MAP_NAMES.get((st.map_bank, st.map_num), '?')} "
      f"pos=({st.player_x},{st.player_y})")
print(f"\n_exit_dest learned ({len(pl._exit_dest)} entries):")
for k, v in pl._exit_dest.items():
    print(f"   {k} -> {v}")

h.emulator.close()
