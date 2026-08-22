"""Diagnostic: on MT MOON B 2F the agent wins a trainer battle, the screen
returns to the OVERWORLD showing post-battle dialogue ("Darn it all! My
associates won't stand for this!"), but RAM still reports in_battle=True. So
_navigate_step routes every step to the battle handler, which - with all
enemies fainted, active_slot None - presses a single bare A and nothing else.
515 steps burned that way.

Distinguish the two candidate causes, which need different fixes:
  (a) dialogue simply is not being drained (one A per step is too slow / the
      press does not register) -> in_battle clears once drained
  (b) the in_battle FLAG is stale-true even though the game is back in the
      overworld -> the agent is trapped, since the battle branch never yields

Drive the inputs directly and watch in_battle and the player's position.

    python scripts/_mtmoon_stuck_state_probe.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.state import MAP_NAMES

OUT = Path("runs")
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
cfg.catch_when_rewarded = True
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
sr = h.state_reader
st = sr.read()

for _n, target, budget in LEGS:
    for _ in range(budget):
        if (st.map_bank, st.map_num) == target:
            break
        if h._handle_battle(st):
            st = sr.read()
        st = h._navigate_step(st, target)

run_len = 0
for i in range(600):
    if st.in_battle:
        run_len += 1
        if run_len == 40:
            print(f"reached the stuck state at step {i}")
            break
    else:
        run_len = 0
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, CERULEAN)
else:
    print("never reached the stuck state"); h.emulator.close(); sys.exit(1)


def report(tag):
    s = sr.read()
    print(f"  {tag:28} in_battle={str(s.in_battle):5} "
          f"pos=({s.player_x},{s.player_y}) map={MAP_NAMES.get((s.map_bank,s.map_num),'?')}")
    return s


report("at stuck state")

# (1) Drain with A the way _clear_stuck_dialog does - 12 presses, not one.
for _ in range(12):
    h.emulator.press("a", hold_frames=cfg.emulator.action_hold_frames,
                     release_frames=cfg.emulator.action_release_frames)
    h.emulator.step(16)
s = report("after 12x A")

# (2) B presses, which advance text without confirming anything.
for _ in range(12):
    h.emulator.press("b", hold_frames=6, release_frames=5)
    h.emulator.step(16)
s = report("after 12x B")

# (3) Can the player MOVE? If yes the game is in the overworld and the
#     in_battle flag is simply lying.
before = (s.player_x, s.player_y)
for d in ("down", "up", "left", "right"):
    h.emulator.press(d, hold_frames=cfg.emulator.action_hold_frames,
                     release_frames=cfg.emulator.action_release_frames)
    h.emulator.step(8)
s = report("after 4 direction presses")
print(f"\n  moved? {before} -> ({s.player_x},{s.player_y}) : "
      f"{'YES' if (s.player_x, s.player_y) != before else 'no'}")

# (4) A lot more A, in case the script is simply long.
for _ in range(60):
    h.emulator.press("a", hold_frames=cfg.emulator.action_hold_frames,
                     release_frames=cfg.emulator.action_release_frames)
    h.emulator.step(12)
report("after 60 more A")

try:
    from PIL import Image
    Image.fromarray(h.emulator.screenshot()).save(OUT / "_mtmoon_after_drain.png")
    print("  saved runs/_mtmoon_after_drain.png")
except Exception as e:                                  # noqa: BLE001
    print(f"  (screenshot failed: {e})")

h.emulator.close()
