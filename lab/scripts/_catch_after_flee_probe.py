"""Diagnostic: verify attempt_catch actually throws a ball AFTER a flee has
parked the battle-menu cursor on RUN - the exact precondition that made it
select RUN and flee instead (fixed 9df25c6).

Decisive signal, and deliberately not "did we catch something": the bag's
ball count DROPS the instant a ball is really thrown. A catch can legitimately
fail (it is a probability check), but a ball leaving the bag proves the
sequence reached the POKE BALLS pocket rather than selecting RUN.

    python scripts/_catch_after_flee_probe.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES

name_to_map = {v: k for k, v in MAP_NAMES.items()}
ROUTE_1 = name_to_map["ROUTE 1"]
VIRIDIAN = name_to_map["VIRIDIAN CITY"]

cfg = ExperimentConfig.from_file("configs/firered_llm.json")
cfg.max_steps = 20000
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader
st = sr.read()
print(f"catch_when_rewarded = {cfg.catch_when_rewarded}")

# Get to Route 1's grass.
for i in range(200):
    if (st.map_bank, st.map_num) == ROUTE_1:
        break
    st = h._navigate_step(st, ROUTE_1)
print(f"on {MAP_NAMES.get((st.map_bank, st.map_num))} "
      f"({st.player_x},{st.player_y}) balls={st.ball_count}")


def walk_to_encounter(limit=400):
    global st
    for _ in range(limit):
        if st.in_battle:
            return True
        st = h._navigate_step(st, VIRIDIAN)
    return False


# --- 1. First wild battle: FLEE it, which parks the cursor on RUN ---------
if not walk_to_encounter():
    print("no encounter found; cannot set up the precondition")
    h.emulator.close(); sys.exit(1)
print(f"\n[1] wild battle: catchable={st.is_catchable_battle} "
      f"can_flee={st.can_flee} balls={st.ball_count}")
h.emulator.escape_battle(
    is_in_battle=lambda: sr.read().in_battle,
    can_flee=lambda: sr.read().can_flee,
    party_hp=lambda: [p.current_hp for p in sr.read().party])
st = sr.read()
print(f"    fled -> in_battle={st.in_battle}. "
      f"CURSOR IS NOW ON RUN - the precondition for the bug.")

# --- 2. Second wild battle: try to CATCH, with the cursor still on RUN ----
if not walk_to_encounter():
    print("no second encounter; inconclusive")
    h.emulator.close(); sys.exit(1)

balls_before = st.ball_count
party_before = len(st.party)
print(f"\n[2] wild battle: catchable={st.is_catchable_battle} "
      f"balls={balls_before} party={party_before}")

caught = h.emulator.attempt_catch(
    is_in_battle=lambda: sr.read().in_battle,
    party_size=lambda: len(sr.read().party),
    ball_count=lambda: sr.read().ball_count)
st = sr.read()
balls_after = st.ball_count
party_after = len(st.party)

print(f"\n=== RESULT ===")
print(f"  balls {balls_before} -> {balls_after}   "
      f"(thrown: {balls_before - balls_after})")
print(f"  party {party_before} -> {party_after}   caught={caught}")
if balls_after < balls_before:
    print("  PASS: a ball actually left the bag - attempt_catch reached the "
          "POKE BALLS pocket despite the cursor starting on RUN.")
else:
    print("  FAIL: no ball thrown - the sequence never reached the bag "
          "(this is what the RUN-cursor bug looked like).")

h.emulator.close()
