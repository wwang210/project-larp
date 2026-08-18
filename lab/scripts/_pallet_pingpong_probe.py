"""Diagnostic (throwaway): fast-forward to the Pallet Town <-> Route 1
ping-pong found while targeting Pewter City directly from inside Viridian
Forest, then log the planner's per-step exit-choice decision once there -
same technique as _pingpong_decision_probe.py, different location.

    python scripts/_pallet_pingpong_probe.py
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

name_to_map = {v: k for k, v in MAP_NAMES.items()}
LEGS = [
    ("Route 1", name_to_map["ROUTE 1"]),
    ("Viridian City", name_to_map["VIRIDIAN CITY"]),
    ("Route 22", name_to_map["ROUTE 22"]),
    ("Route 2", name_to_map["ROUTE 2"]),
    ("Viridian Forest", name_to_map["VIRIDIAN FOREST"]),
]
PEWTER = name_to_map["PEWTER CITY"]
PALLET = name_to_map["PALLET TOWN"]
ROUTE1 = name_to_map["ROUTE 1"]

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

print(f"reached forest, now fast-forwarding toward Pewter until the "
      f"Pallet<->Route1 oscillation starts...")
for i in range(260):
    cur = (st.map_bank, st.map_num)
    if cur == PEWTER:
        print(f"[{i}] reached Pewter early, no oscillation to inspect")
        h.emulator.close()
        sys.exit(0)
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, PEWTER)

pl = h._nav_planner
orig_choose = pl._choose_goals


def logged_choose(node, exits, walkable, region_tiles, player_pos):
    target = pl._forward_target()
    seen = pl._seen_maps()
    print(f"\n--- node={node} pos={player_pos} target={target}")
    for eid, tiles, dmap in exits:
        tried = (node, eid) in pl._exit_dest
        d = F.bfs_distance(walkable, player_pos, tiles)
        print(f"    exit {eid}  dmap={dmap} ({MAP_NAMES.get(dmap,'?')})  "
              f"tried={tried}  unseen={dmap not in seen}  dist={d}")
    out = orig_choose(node, exits, walkable, region_tiles, player_pos)
    print(f"    CHOSEN ORDER: {[eid for eid, _ in out][:4]}")
    return out


pl._choose_goals = logged_choose

import os
STEPS = int(os.environ.get("PROBE_STEPS", "12"))
for i in range(STEPS):
    cur = (st.map_bank, st.map_num)
    print(f"\n[step {i}] map={MAP_NAMES.get(cur,'?')} pos=({st.player_x},{st.player_y})")
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, PEWTER)

print(f"\n_exit_dest at PALLET/ROUTE1:")
for k, v in pl._exit_dest.items():
    if k[0][:2] in (PALLET, ROUTE1):
        print(f"   {k} -> {v}")
print(f"\nnode_exits at PALLET/ROUTE1 nodes:")
for k, v in pl._node_exits.items():
    if k[:2] in (PALLET, ROUTE1):
        print(f"   {k} -> {v}")

h.emulator.close()
