"""Trace the SAME stuck Route 3 trainer battle from turn 1 (not just after a
stall is detected) - text-only HP dump every turn, screenshot right around
any transition (a new faint, or in_battle flipping) to find exactly where
it actually breaks, since the stall-detection window alone shows it's
already broken well before turn 62.

    python scripts/_r3_full_battle_trace.py [max_turns]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.frontier import FrontierPlanner
from tesserack import battle

MAX_TURNS = int(sys.argv[1]) if len(sys.argv) > 1 else 70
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


def act_and_settle(action):
    before = (prev.player_x, prev.player_y)
    h.emulator.press(action, hold_frames=cfg.emulator.action_hold_frames,
                     release_frames=cfg.emulator.action_release_frames,
                     frame_skip=cfg.emulator.frame_skip)
    s = h.state_reader.read()
    for _ in range(6):
        if (s.player_x, s.player_y) != before:
            break
        h.emulator.step(8)
        s = h.state_reader.read()
    return s


def shot(name):
    try:
        from PIL import Image
        Image.fromarray(h.emulator.screenshot()).save(OUT / f"{name}.png")
        print(f"        saved runs/{name}.png")
    except Exception as e:                            # noqa: BLE001
        print(f"        (screenshot failed: {e})")


# --- walk to the trainer battle, exactly as before ---
stuck = 0
for i in range(300):
    if h._handle_battle(prev):
        prev = h.state_reader.read()
    if prev.in_battle:
        if prev.is_trainer_battle:
            print(f"TRAINER BATTLE at step {i}, map={prev.map_name!r}")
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
else:
    print("never reached a trainer battle")
    h.emulator.close()
    sys.exit(0)

shot("_r3trace_00_start")
last_fainted = sum(1 for p in prev.party if p.current_hp == 0)
print(f"turn 0: hp={[p.current_hp for p in prev.party]} fainted={last_fainted}")

for t in range(1, MAX_TURNS + 1):
    prev = h._handle_trainer_battle(prev)
    fainted = sum(1 for p in prev.party if p.current_hp == 0)
    hp = [p.current_hp for p in prev.party]
    changed = fainted != last_fainted
    print(f"turn {t}: in_battle={prev.in_battle} hp={hp} fainted={fainted}"
          + ("  <<< FAINT COUNT CHANGED" if changed else ""))
    if changed:
        shot(f"_r3trace_{t:02d}_faintchange")
    elif t <= 5 or t % 10 == 0:
        shot(f"_r3trace_{t:02d}")
    last_fainted = fainted
    if not prev.in_battle:
        print(f"battle ended at turn {t}")
        break

h.emulator.close()
