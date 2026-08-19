"""Diagnostic (throwaway): reach Viridian Forest the live way, then target
PEWTER CITY and log the planner's actual per-step exit choice - every
candidate with its priority inputs (tried / unseen / distance) and the
resulting order. The multi-seed measurement showed `navigate: Pewter City`
fails 0/7 attempts; this shows exactly WHICH exit it prefers and why.

    python scripts/_forest_to_pewter_decision_probe.py [steps]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig, CHECKPOINTS
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES
from tesserack import frontier as F

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 40

name_to_map = {v: k for k, v in MAP_NAMES.items()}
LEGS = [
    ("Route 1", name_to_map["ROUTE 1"]),
    ("Viridian City", name_to_map["VIRIDIAN CITY"]),
    ("Route 22", name_to_map["ROUTE 22"]),
    ("Route 2", name_to_map["ROUTE 2"]),
    ("Viridian Forest", name_to_map["VIRIDIAN FOREST"]),
]
PEWTER = name_to_map["PEWTER CITY"]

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
        print(f"FAILED to reach {leg_name}; aborting")
        h.emulator.close()
        sys.exit(1)

pl = h._nav_planner
print("\n=== checkpoint ladder (map_visited entries) ===")
for i, cp in enumerate(CHECKPOINTS):
    mv = cp.get("map_visited")
    if mv:
        print(f"  [{i}] {mv} -> {pl._name_to_map.get(mv)}")
print(f"\ncheckpoint frontier idx = {pl._checkpoint_frontier_idx()}")
print(f"seen maps = {sorted(MAP_NAMES.get(m, m) for m in pl._seen_maps())}")

print("\n" + "=" * 70)
print("Targeting PEWTER CITY with full decision logging")
print("=" * 70)

orig_choose = pl._choose_goals


def logged_choose(node, exits, walkable, region_tiles, player_pos):
    target = pl._forward_target()
    seen = pl._seen_maps()
    print(f"\n--- node={node} ({MAP_NAMES.get(node[:2],'?')}) pos={player_pos} "
          f"target={target} ({MAP_NAMES.get(target,'?')})")
    for eid, tiles, dmap in exits:
        tried = (node, eid) in pl._exit_dest
        d = F.bfs_distance(walkable, player_pos, tiles)
        print(f"    exit {eid}  dmap={dmap} ({MAP_NAMES.get(dmap,'?')})  "
              f"tried={tried}  unseen={dmap not in seen}  dist={d}")
    print(f"    _route_toward_target_map -> {pl._route_toward_target_map(node, target)}")
    print(f"    _route_to_untried        -> {pl._route_to_untried(node)}")
    out = orig_choose(node, exits, walkable, region_tiles, player_pos)
    print(f"    CHOSEN ORDER: {[eid for eid, _ in out][:4]}")
    return out


pl._choose_goals = logged_choose

last_map = None
for i in range(STEPS):
    cur = (st.map_bank, st.map_num)
    if cur == PEWTER:
        print(f"\n[{i}] REACHED PEWTER CITY")
        break
    if cur != last_map:
        print(f"\n########## [step {i}] NOW ON {MAP_NAMES.get(cur,'?')} "
              f"pos=({st.player_x},{st.player_y}) ##########")
        last_map = cur
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, PEWTER)

print(f"\nfinal: {MAP_NAMES.get((st.map_bank, st.map_num), '?')} "
      f"pos=({st.player_x},{st.player_y})")
h.emulator.close()
