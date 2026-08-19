"""Diagnostic (throwaway): ground-truth what ROUTE 3 actually connects to,
straight from RAM, and test which next-hop the planner can really reach.

The guide chains ROUTE 3 -> ROUTE 4 (its `next` comes from walkthrough section
order, and that walkthrough covers Route 4 in two parts straddling Mt. Moon),
while CHECKPOINTS and measure_progress's FORWARD_ROUTE both go ROUTE 3 -> MT
MOON 1F. Every multi-seed run dies on repeated full-budget `navigate: Route 4`
from Route 3. This settles which adjacency is real without relying on anyone's
memory of the game's map.

    python scripts/_route3_adjacency_probe.py [budget]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES

BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 400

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
MT_MOON = name_to_map["MT MOON 1F"]
ROUTE_4 = name_to_map["ROUTE 4"]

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
            print(f"reached {leg_name} in {i} steps")
            break
        if h._handle_battle(st):
            st = sr.read()
        st = h._navigate_step(st, target)
    else:
        print(f"FAILED to reach {leg_name} within {budget}; aborting")
        h.emulator.close()
        sys.exit(1)

print(f"\n=== GROUND TRUTH: what ROUTE 3 declares, from RAM ===")
print(f"standing at ({st.player_x},{st.player_y}) on "
      f"{MAP_NAMES.get((st.map_bank, st.map_num))}")
conns = sr.read_connections()
print(f"connections ({len(conns)}):")
for d, b, n in conns:
    print(f"   dir={d} -> {MAP_NAMES.get((b, n), '?')} {(b, n)}")
warps = sr.read_warps()
print(f"warps ({len(warps)}):")
for b, n, wx, wy in warps:
    print(f"   -> {MAP_NAMES.get((b, n), '?')} {(b, n)} at ({wx},{wy})")

print(f"\n=== TEST: navigate ROUTE 3 -> MT MOON 1F (budget {BUDGET}) ===")
last = None
for i in range(BUDGET):
    cur = (st.map_bank, st.map_num)
    if cur == MT_MOON:
        print(f"[{i}] REACHED MT MOON 1F")
        break
    if cur != last:
        print(f"[{i}] on {MAP_NAMES.get(cur,'?')} ({st.player_x},{st.player_y})")
        last = cur
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, MT_MOON)
else:
    print(f"DID NOT REACH MT MOON 1F within {BUDGET}; "
          f"final {MAP_NAMES.get((st.map_bank, st.map_num),'?')}")

print(f"\n=== then: continue to ROUTE 4 (budget {BUDGET}) ===")
last = None
for i in range(BUDGET):
    cur = (st.map_bank, st.map_num)
    if cur == ROUTE_4:
        print(f"[{i}] REACHED ROUTE 4")
        break
    if cur != last:
        print(f"[{i}] on {MAP_NAMES.get(cur,'?')} ({st.player_x},{st.player_y})")
        last = cur
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, ROUTE_4)
else:
    print(f"DID NOT REACH ROUTE 4 within {BUDGET}; "
          f"final {MAP_NAMES.get((st.map_bank, st.map_num),'?')}")

h.emulator.close()
