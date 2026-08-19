"""Diagnostic: map the FORCED-SWITCH party screen's cursor layout empirically.

The agent hangs there selecting a FAINTED Pokemon ("<name> has no energy left
to battle!") forever. send_out_healthy assumes UP x6 normalises the cursor to
SLOT 0 and then DOWN x target reaches the target - but that screen is a TWO
COLUMN layout (slot 0 is a separate large card on the left, slots 1-5 stack on
the right), so UP may normalise to slot 1 instead, putting every selection one
slot too far.

Do not guess the layout: press one key at a time and screenshot after each, so
the cursor's real movement is visible. Screenshots land in runs/_party_*.png.

    python scripts/_party_screen_layout_probe.py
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

OUT = Path("runs")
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
ROUTE_4 = name_to_map["ROUTE 4"]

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


def shot(name):
    try:
        from PIL import Image
        Image.fromarray(h.emulator.screenshot()).save(OUT / f"_party_{name}.png")
        print(f"    saved runs/_party_{name}.png")
    except Exception as e:                                # noqa: BLE001
        print(f"    (screenshot failed: {e})")


# Walk until the party screen is up: a battle where some party member has
# fainted and the run has stalled in it.
print("walking to the forced-switch state...")
stuck = 0
for i in range(600):
    if st.in_battle:
        stuck += 1
        hps = [p.current_hp for p in st.party]
        if stuck > 60 and any(hp == 0 for hp in hps) and any(hp > 0 for hp in hps):
            print(f"\nreached the stuck forced-switch state at step {i}")
            print(f"  party HP: {[(p.species_name, p.current_hp) for p in st.party]}")
            first_healthy = next(i for i, hp in enumerate(hps) if hp > 0)
            print(f"  first healthy slot (send_out_healthy's target) = {first_healthy}")
            break
    else:
        stuck = 0
    if h._handle_battle(st):
        st = sr.read()
    st = h._navigate_step(st, ROUTE_4)
else:
    print("never reached the forced-switch state")
    h.emulator.close(); sys.exit(1)

# Now map the cursor. B first (should NOT dismiss this screen), then one
# directional press at a time with a screenshot after each.
shot("00_arrived")
for _ in range(5):
    h.emulator.press("b", hold_frames=6, release_frames=5)
h.emulator.step(20)
shot("01_after_B")
print("  after B presses (this screen should NOT be dismissable by B)")

for n in range(6):
    h.emulator.press("up", hold_frames=8, release_frames=6)
    h.emulator.step(6)
shot("02_after_UP_x6")
print("  after UP x6 - send_out_healthy assumes this is SLOT 0")

h.emulator.press("left", hold_frames=8, release_frames=6)
h.emulator.step(6)
shot("03_after_LEFT")
print("  after one LEFT - if slot 0 is a left-hand card, THIS is slot 0")

for n in range(3):
    h.emulator.press("down", hold_frames=8, release_frames=6)
    h.emulator.step(6)
    shot(f"04_after_DOWN_x{n + 1}")
    print(f"  after DOWN x{n + 1}")

h.emulator.close()
