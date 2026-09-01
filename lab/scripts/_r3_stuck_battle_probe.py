"""Screenshot-diagnose the real, live-confirmed stuck battle (2026-08-31):
seed 3000, configs/firered_pure_rl.json, a trainer battle starting around
step 158 that ran 242+ turns with ZERO HP change on either side -
choose_move_index kept picking the same 0-power move (move_id 84, all other
moves presumably out of usable options too). Replays the EXACT same walk
battle_stress_run.py takes (now-fixed checkpoint-ladder fallback, no
set_target) up to the battle, then screenshots every turn through it -
the method that found every prior menu-cursor bug in this project.

    python scripts/_r3_stuck_battle_probe.py [turns]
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

TURNS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
OUT = Path("runs")
OUT.mkdir(exist_ok=True)

cfg = ExperimentConfig.from_file("configs/firered_pure_rl.json")
cfg.max_steps = 300
cfg.save_checkpoints = False
cfg.seed = 3000
cfg.catch_when_rewarded = False
cfg.auto_escape_battles = False   # fight_wild=1, matches the stress run

random.seed(3000); np.random.seed(3000)
h = Harness(cfg, enable_server=False)
planner = FrontierPlanner()   # fresh, no persisted cache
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


def dump(tag, s):
    p_idx = battle.active_slot(s.party)
    e_idx = battle.active_slot(s.enemy_party)
    print(f"  [{tag}] in_battle={s.in_battle} p_idx={p_idx} e_idx={e_idx}")
    print(f"        party: {[(m.species_name, m.level, m.current_hp) for m in s.party]}")
    if s.enemy_party:
        print(f"        enemy: {[(m.species_name, m.level, m.current_hp) for m in s.enemy_party]}")
    if p_idx is not None:
        pm = s.party[p_idx]
        print(f"        active moves (id, pp): {pm.moves!r}")

# --- walk + fight, exactly like battle_stress_run.py, no set_target - fight
# THROUGH every battle normally (there are 4 before the stuck one, per the
# original run's log) and only start screenshotting once the actual stall
# condition fires (no HP change for STALL_TURN_LIMIT turns), so this is
# reliably the SAME battle that hung live, not just "the first one found". ---
STALL_TURN_LIMIT = 60
stuck = 0
in_trainer_battle = False
battle_turn_count = 0
last_hp_signature = None
stall_run = 0
capturing = False
shots_taken = 0

for i in range(300):
    if h._handle_battle(prev):
        prev = h.state_reader.read()
    if prev.in_battle:
        if not in_trainer_battle:
            in_trainer_battle = True
            battle_turn_count = 0
            stall_run = 0
            last_hp_signature = None
        hp_sig = (tuple(p.current_hp for p in prev.party),
                  tuple(p.current_hp for p in prev.enemy_party) if prev.enemy_party else ())
        stall_run = stall_run + 1 if hp_sig == last_hp_signature else 0
        last_hp_signature = hp_sig

        if not capturing and stall_run >= STALL_TURN_LIMIT:
            capturing = True
            print(f"\nSTALL DETECTED at step {i}, battle_turn={battle_turn_count} "
                  f"pos=({prev.player_x},{prev.player_y}) map={prev.map_name!r}")
            shot("_r3stuck_00_at_stall_detection")
            dump("at stall detection", prev)

        prev = h._handle_trainer_battle(prev)
        battle_turn_count += 1

        if capturing:
            shots_taken += 1
            shot(f"_r3stuck_{shots_taken:02d}")
            dump(f"turn after stall, #{shots_taken}", prev)
            if shots_taken >= TURNS:
                print(f"\ncaptured {shots_taken} turns after stall detection - stopping")
                break
        continue
    else:
        if in_trainer_battle:
            in_trainer_battle = False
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
    if not capturing:
        print("never hit the stall within 300 steps")

h.emulator.close()
