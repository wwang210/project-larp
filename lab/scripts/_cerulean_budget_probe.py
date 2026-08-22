"""Diagnostic: the new frontier. Seeds reach MT MOON 1F in ~21 steps, then
`navigate: Cerulean City` fails its full 600-step budget - from inside the
cave, which must be traversed (1F -> B1F -> B2F -> out to Route 4's far side)
before Cerulean is reachable.

Budget-account it first, as always: the last four "walls" were three hung
menus and a silent name-resolution failure, and steps-in-battle vs
steps-that-moved separated them instantly. Also dumps Mt. Moon 1F's declared
warps, so the cave's real topology is known rather than assumed.

    python scripts/_cerulean_budget_probe.py [budget]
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
CATCH = os.environ.get("CATCH", "1") == "1"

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
    ("Mt Moon 1F", name_to_map["MT MOON 1F"], 200),
]
CERULEAN = name_to_map["CERULEAN CITY"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 20000
cfg.catch_when_rewarded = CATCH
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader
st = sr.read()
print(f"catch_when_rewarded = {cfg.catch_when_rewarded}")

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

print(f"\n=== GROUND TRUTH: MT MOON 1F, from RAM ===")
print(f"standing at ({st.player_x},{st.player_y})")
for d, b, n in sr.read_connections():
    print(f"   connection dir={d} -> {MAP_NAMES.get((b, n), '?')}")
for b, n, wx, wy in sr.read_warps():
    print(f"   warp -> {MAP_NAMES.get((b, n), '?')} at ({wx},{wy})")

print(f"\n=== MT MOON 1F -> CERULEAN CITY, budget {BUDGET} ===")
in_battle = moved = wild = 0
last_pos = (st.player_x, st.player_y)
last_map = None
for i in range(BUDGET):
    cur = (st.map_bank, st.map_num)
    if cur == CERULEAN:
        print(f"\n[{i}] REACHED CERULEAN CITY (battle {in_battle}, walk {moved})")
        break
    if cur != last_map:
        print(f"  [{i}] NEW MAP: {MAP_NAMES.get(cur,'?')} ({st.player_x},{st.player_y})")
        last_map = cur
    if st.in_battle:
        in_battle += 1
    if h._handle_battle(st):
        wild += 1
        st = sr.read()
    st = h._navigate_step(st, CERULEAN)
    if (st.player_x, st.player_y) != last_pos:
        moved += 1
        last_pos = (st.player_x, st.player_y)
    if i % 50 == 0:
        print(f"    [{i:3d}] {MAP_NAMES.get((st.map_bank,st.map_num),'?')} "
              f"({st.player_x},{st.player_y}) in_battle={st.in_battle} | "
              f"battle={in_battle} walk={moved} wild={wild}")
else:
    print(f"\nDID NOT REACH within {BUDGET}")
    print(f"  final: {MAP_NAMES.get((st.map_bank,st.map_num),'?')} "
          f"({st.player_x},{st.player_y})")
    print(f"  steps IN BATTLE : {in_battle}")
    print(f"  steps that MOVED: {moved}")
    print(f"  unaccounted     : {BUDGET - in_battle - moved}")
    print("\n  battle >> moved  => a hung menu")
    print("  moved >> battle  => a real routing/exploration gap")

h.emulator.close()
