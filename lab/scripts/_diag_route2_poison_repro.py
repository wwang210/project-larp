"""Instrumented repro for the Route 22 -> Route 2 stall found 2026-08-23
while live-validating the exit-crossing stall fix (f19b355) against the real
shared-cache production scenario.

Seed 7's shared-cache run: Route 1 recovered correctly in 233 steps (the
fixed bug, confirmed working), then `navigate: Route 2` failed its full
600-step budget TWICE in a row (1200 steps) and the run ended stuck on
Route 22, never reaching Route 2 - a DIFFERENT symptom (no single-tile
freeze visible in the log) from a cache built by that same run's own earlier
legs. Same method as `_diag_cache_poison_repro.py`: two independent Harness
boots in ONE process with a PRIVATE cache path, so the exact divergence is
named instead of guessed at.

Phase 1: fresh planner, walk boot -> Route 2 (a full early-game traversal),
          save its graph to a private path.
Phase 2: a SECOND, independent Harness (fresh emulator boot, same fixture),
          planner LOADS phase 1's cache, attempts the identical walk.
          Every step prints node identity, known exits, tried state, and
          the chosen action once within Route 22 (where the real run's
          divergence must live, since Route 1/Viridian/Route 22 all
          completed normally in production).

    python scripts/_diag_route2_poison_repro.py [steps]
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

CACHE_PATH = Path(__file__).resolve().parent.parent / "runs" / "_diag" / "repro_route2_cache.json"
CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
if CACHE_PATH.exists():
    CACHE_PATH.unlink()

name_to_map = {v: k for k, v in MAP_NAMES.items()}
ROUTE2 = name_to_map["ROUTE 2"]
ROUTE22 = name_to_map["ROUTE 22"]
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 700


def make_harness():
    cfg = ExperimentConfig.from_file("configs/firered_llm.json")
    cfg.max_steps = 20000
    random.seed(0)
    np.random.seed(0)
    return Harness(cfg, enable_server=False)


def run(label, planner, log, verbose_after_map=None):
    h = make_harness()
    h._nav_planner = planner
    sr = h.state_reader
    st = sr.read()
    for i in range(STEPS):
        cur = (st.map_bank, st.map_num)
        if cur == ROUTE2:
            log.append((i, "REACHED ROUTE2", None, None, None))
            print(f"[{label}] [{i:4d}] REACHED ROUTE 2")
            break
        pos_before = (st.player_x, st.player_y)
        if h._handle_battle(st):
            st = sr.read()
        st = h._navigate_step(st, ROUTE2)
        pos_after = (st.player_x, st.player_y)
        node = planner._cur_node
        exits = sorted(planner._node_exits.get(node, ())) if node else None
        untried = planner._has_untried(node) if node else None
        log.append((i, MAP_NAMES.get(cur, "?"), pos_before, pos_after, (node, exits, untried)))
        verbose = (i % 25 == 0 or pos_before == pos_after
                   or (verbose_after_map is not None and cur == verbose_after_map))
        if verbose:
            moved = "MOVED" if pos_before != pos_after else "STILL"
            print(f"[{label}] [{i:4d}] {MAP_NAMES.get(cur,'?'):30s} "
                  f"{pos_before}->{pos_after} {moved}  node={node} "
                  f"exits={exits} has_untried={untried}")
    else:
        print(f"[{label}] DID NOT REACH ROUTE 2 within {STEPS} steps")
    h.emulator.close()
    return log


print("=" * 70)
print("PHASE 1: fresh planner (no cache), walk boot -> Route 2, then save")
print("=" * 70)
p1 = FrontierPlanner()
log1 = run("PHASE1-fresh", p1, [])
p1.save_cache(CACHE_PATH)
print(f"\nSaved phase-1 cache to {CACHE_PATH} ({CACHE_PATH.stat().st_size} bytes)")

print()
print("=" * 70)
print("PHASE 2: SECOND fresh boot, planner LOADS phase-1's cache")
print("=" * 70)
p2 = FrontierPlanner()
loaded = p2.load_cache(CACHE_PATH)
print(f"load_cache() returned: {loaded}")
log2 = run("PHASE2-poisoned", p2, [], verbose_after_map=ROUTE22)

print()
print("=" * 70)
print("DIVERGENCE CHECK")
print("=" * 70)
n = min(len(log1), len(log2))
for i in range(n):
    i1, map1, pb1, pa1, meta1 = log1[i]
    i2, map2, pb2, pa2, meta2 = log2[i]
    if pa1 != pa2 or map1 != map2:
        print(f"FIRST DIVERGENCE at step {i}:")
        print(f"  PHASE1: map={map1} {pb1}->{pa1} meta={meta1}")
        print(f"  PHASE2: map={map2} {pb2}->{pa2} meta={meta2}")
        break
else:
    print(f"No divergence in first {n} steps (one run may have finished early)")
