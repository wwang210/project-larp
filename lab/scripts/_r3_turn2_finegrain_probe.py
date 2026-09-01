"""Fine-grained, press-by-press trace of turn 2 (the exact turn Mankey
faints and the stuck party-select screen first appears) - replicates
fight_with_move's own sequence manually with a screenshot after every
stage, since a stall at 60-turn granularity can't show WHICH press breaks.

    python scripts/_r3_turn2_finegrain_probe.py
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


shots = {"n": 0}
def shot(tag):
    shots["n"] += 1
    try:
        from PIL import Image
        name = f"_r3turn2_{shots['n']:02d}_{tag}"
        Image.fromarray(emu.screenshot()).save(OUT / f"{name}.png")
        print(f"  [{tag}] saved runs/{name}.png  "
              f"hp={[p.current_hp for p in h.state_reader.read().party]}")
    except Exception as e:                            # noqa: BLE001
        print(f"  ({tag}: screenshot failed: {e})")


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

# --- turn 1: normal, via the real high-level call ---
prev = h._handle_trainer_battle(prev)
print(f"after turn 1: hp={[p.current_hp for p in prev.party]}")

# --- turn 2: Mankey faints here. Replicate fight_with_move's OWN sequence
# manually, one stage at a time, with a screenshot after each. ---
p_idx = battle.active_slot(prev.party)
e_idx = battle.active_slot(prev.enemy_party)
player_mon, enemy_mon = prev.party[p_idx], prev.enemy_party[e_idx]
move_idx = battle.choose_move_index(
    player_mon.moves, battle.species_types(player_mon.species_id),
    battle.species_types(enemy_mon.species_id),
    attacker_level=player_mon.level, defender_hp=enemy_mon.current_hp)
print(f"turn 2: p_idx={p_idx} chosen move_idx={move_idx}")

hold, rel = cfg.emulator.action_hold_frames, cfg.emulator.action_release_frames

shot("00_before_anything")

for _ in range(30):
    emu.press("b", hold_frames=6, release_frames=5)
emu.step(20)
shot("01_after_priming_b")

for _ in range(2):
    emu.press("up", hold_frames=8, release_frames=6)
for _ in range(2):
    emu.press("left", hold_frames=8, release_frames=6)
emu.step(6)
shot("02_after_up_left")

emu.press("a", hold_frames=8, release_frames=6)
emu.step(20)
shot("03_after_open_fight")

if move_idx in (1, 3):
    emu.press("right", hold_frames=8, release_frames=6)
    emu.step(6)
if move_idx in (2, 3):
    emu.press("down", hold_frames=8, release_frames=6)
    emu.step(6)
emu.press("a", hold_frames=8, release_frames=6)
emu.step(40)
shot("04_after_move_selected")

for _ in range(20):
    emu.press("b", hold_frames=6, release_frames=5)
emu.step(10)
shot("05_after_clearing_b")

hps = [p.current_hp for p in h.state_reader.read().party]
print(f"  post-move hp={hps}")
fainted = sum(1 for hp in hps if hp == 0)
print(f"  fainted count now {fainted}")

if fainted >= 2:
    print("  calling send_out_healthy now, step by step...")
    target = next((i for i, hp in enumerate(hps) if hp > 0), None)
    print(f"  target slot = {target}")
    for _ in range(6):
        emu.press("up", hold_frames=6, release_frames=5)
    shot("06_after_up_x6")
    for _ in range(2):
        emu.press("left", hold_frames=6, release_frames=5)
    shot("07_after_left_x2")
    for _ in range(target):
        emu.press("down", hold_frames=6, release_frames=5)
    shot(f"08_after_down_x{target}")
    emu.press("a", hold_frames=8, release_frames=6)
    emu.step(10)
    shot("09_after_first_a")
    emu.press("a", hold_frames=8, release_frames=6)
    emu.step(30)
    shot("10_after_second_a")

st = h.state_reader.read()
print(f"final: in_battle={st.in_battle} hp={[p.current_hp for p in st.party]}")
h.emulator.close()
