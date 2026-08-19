"""Diagnostic: the new frontier. 3/4 seeds walk Route 3 -> Route 4 in ~141
steps, then `navigate: Mt. Moon 1F` fails its full 600-step budget twice.

Budget-account it before assuming a routing gap: the last THREE "navigation
walls" in this project all turned out to be hung menus, and the tell was
steps-in-battle vastly exceeding steps-that-moved. Also dumps Route 4's
RAM-declared connections and warps, so the real adjacency is known rather
than recalled.

    python scripts/_mtmoon_budget_probe.py [budget]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES

BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 600
CATCH = os.environ.get("CATCH", "1") == "1"     # default ON: matches the real runs

name_to_map = {v: k for k, v in MAP_NAMES.items()}
LEGS = [
    ("Route 1", name_to_map["ROUTE 1"], 150),
    ("Viridian City", name_to_map["VIRIDIAN CITY"], 150),
    ("Route 22", name_to_map["ROUTE 22"], 150),
    ("Route 2", name_to_map["ROUTE 2"], 150),
    ("Viridian Forest", name_to_map["VIRIDIAN FOREST"], 200),
    ("Pewter City", name_to_map["PEWTER CITY"], 400),
    ("Route 3", name_to_map["ROUTE 3"], 300),
    ("Route 4", name_to_map["ROUTE 4"], 400),
]
MT_MOON = name_to_map["MT MOON 1F"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 20000
cfg.catch_when_rewarded = CATCH
print(f"catch_when_rewarded = {cfg.catch_when_rewarded}")
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader
st = sr.read()

for leg_name, target, budget in LEGS:
    for i in range(budget):
        if (st.map_bank, st.map_num) == target:
            print(f"reached {leg_name} in {i} steps")
            break
        if h._handle_battle(st):
            st = sr.read()
        st = h._navigate_step(st, target)
    else:
        print(f"FAILED to reach {leg_name} within {budget}; aborting")
        h.emulator.close()
        sys.exit(1)

print(f"\n=== GROUND TRUTH: what ROUTE 4 declares, from RAM ===")
print(f"standing at ({st.player_x},{st.player_y})")
for d, b, n in sr.read_connections():
    print(f"   connection dir={d} -> {MAP_NAMES.get((b, n), '?')} {(b, n)}")
for b, n, wx, wy in sr.read_warps():
    print(f"   warp -> {MAP_NAMES.get((b, n), '?')} {(b, n)} at ({wx},{wy})")

print(f"\n=== ROUTE 4 -> MT MOON 1F, budget {BUDGET}: where does it go? ===")
in_battle_steps = 0
moved_steps = 0
wild = 0
last_pos = (st.player_x, st.player_y)
last_map = None
for i in range(BUDGET):
    cur = (st.map_bank, st.map_num)
    if cur == MT_MOON:
        print(f"\n[{i}] REACHED MT MOON 1F  "
              f"(battle {in_battle_steps}, walking {moved_steps})")
        break
    if cur != last_map:
        print(f"  [{i}] NEW MAP: {MAP_NAMES.get(cur,'?')} "
              f"({st.player_x},{st.player_y})")
        last_map = cur
    if st.in_battle:
        in_battle_steps += 1
    if h._handle_battle(st):
        wild += 1
        st = sr.read()
    st = h._navigate_step(st, MT_MOON)
    if (st.player_x, st.player_y) != last_pos:
        moved_steps += 1
        last_pos = (st.player_x, st.player_y)
    if i % 50 == 0:
        print(f"    [{i:3d}] {MAP_NAMES.get((st.map_bank,st.map_num),'?')} "
              f"({st.player_x},{st.player_y}) in_battle={st.in_battle} | "
              f"battle={in_battle_steps} walk={moved_steps} wild={wild}")
else:
    print(f"\nDID NOT REACH within {BUDGET}")
    print(f"  final: {MAP_NAMES.get((st.map_bank,st.map_num),'?')} "
          f"({st.player_x},{st.player_y})")
    print(f"  steps IN BATTLE : {in_battle_steps}")
    print(f"  steps that MOVED: {moved_steps}")
    print(f"  wild encounters : {wild}")
    print(f"  unaccounted     : {BUDGET - in_battle_steps - moved_steps}")
    print("\n  battle >> moved  => a hung menu (the last three walls)")
    print("  moved >> battle  => a real routing/exploration gap")

h.emulator.close()
