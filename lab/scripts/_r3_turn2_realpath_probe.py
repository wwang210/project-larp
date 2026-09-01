"""Trace the REAL fight_with_move/send_out_healthy execution for turn 2 by
wrapping press() to screenshot after every single real press - no manual
re-implementation, so this is exactly what the actual code does, including
however many internal retry attempts it really takes.

    python scripts/_r3_turn2_realpath_probe.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.frontier import FrontierPlanner

OUT = Path("runs")
OUT.mkdir(exist_ok=True)

cfg = ExperimentConfig.from_file("configs/firered_pure_rl.json")
cfg.max_steps = 300
cfg.save_checkpoints = False
cfg.seed = 3000
cfg.catch_when_rewarded = False
cfg.auto_escape_battles = False

random.seed(3000); np.random.seed(3000)
h = Harness(cfg, enable_server=False)
planner = FrontierPlanner()
prev = h.state_reader.read()
emu = h.emulator


def act_and_settle(action):
    before = (prev.player_x, prev.player_y)
    emu.press(action, hold_frames=cfg.emulator.action_hold_frames,
              release_frames=cfg.emulator.action_release_frames,
              frame_skip=cfg.emulator.frame_skip)
    s = h.state_reader.read()
    for _ in range(6):
        if (s.player_x, s.player_y) != before:
            break
        emu.step(8)
        s = h.state_reader.read()
    return s


# --- walk to the trainer battle ---
stuck = 0
for i in range(300):
    if h._handle_battle(prev):
        prev = h.state_reader.read()
    if prev.in_battle:
        if prev.is_trainer_battle:
            print(f"TRAINER BATTLE at step {i}")
            break
        prev = h._handle_trainer_battle(prev)
        continue
    action = planner.act(prev, h.state_reader)
    nxt = act_and_settle(action or "up")
    if (nxt.player_x, nxt.player_y) == (prev.player_x, prev.player_y):
        stuck += 1
        if stuck >= 3:
            nxt = h._clear_stuck_dialog(nxt)
            stuck = 0
    else:
        stuck = 0
    prev = nxt

# --- turn 1: normal ---
prev = h._handle_trainer_battle(prev)
print(f"after turn 1: hp={[p.current_hp for p in prev.party]}")

# --- turn 2: wrap press() to screenshot + log after EVERY real press ---
n = {"i": 0}
real_press = emu.press
real_send_out = emu.send_out_healthy


def logged_press(button, **kw):
    real_press(button, **kw)
    n["i"] += 1
    hps = [p.current_hp for p in h.state_reader.read().party]
    print(f"  press #{n['i']:03d} = {button!r}  hp={hps}")
    if n["i"] % 3 == 0 or button == "a":
        try:
            from PIL import Image
            Image.fromarray(emu.screenshot()).save(OUT / f"_r3real_{n['i']:03d}_{button}.png")
        except Exception as e:                        # noqa: BLE001
            print(f"    (screenshot failed: {e})")


def logged_send_out(party_hp):
    print(f"  >>> send_out_healthy CALLED, hps={list(party_hp())}")
    return real_send_out(party_hp)


emu.press = logged_press
emu.send_out_healthy = logged_send_out

prev = h._handle_trainer_battle(prev)
print(f"after turn 2: in_battle={prev.in_battle} "
      f"hp={[p.current_hp for p in prev.party]}")

h.emulator.close()
