"""Run a trained policy and measure REAL game progress (not just shaping reward),
and capture a GIF so we can actually watch it play.

    python scripts/progress_watch.py <policy.npz> [steps] [start_state] [out.gif]

Tracks, over one long episode at the training epsilon floor: maps entered (in
order), progression checkpoints reached, party growth (starter / catches),
badges, and movement. Emits a timeline of milestones, a summary, and a GIF.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.config import CHECKPOINTS

WEIGHTS = sys.argv[1]
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
STATE = sys.argv[3] if len(sys.argv) > 3 else None
GIF = sys.argv[4] if len(sys.argv) > 4 else "runs/watch.gif"

cfg = ExperimentConfig.from_file("configs/firered_pure_rl.json")
if STATE:
    cfg.emulator.save_state_path = STATE
cfg.max_steps = STEPS
cfg.save_checkpoints = False
cfg.policy.epsilon_start = 0.05
cfg.policy.epsilon_end = 0.05

random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
h.policy.load(WEIGHTS)
h.epsilon = 0.05
task = h._dummy_task()

s0 = h.state_reader.read()
print(f"start: {s0.map_name}  party={len(s0.party)}  badges={s0.badge_count}")
print(f"policy: state_dim={h.policy.state_dim} collision={h.policy.use_collision_grid} "
      f"visited={h.policy.use_visited_grid} bearing={h.policy.use_goal_bearing}\n")

frames = []
CAP_EVERY = max(1, STEPS // 250)  # ~250 frames across the whole run
maps_order = []            # (step, map_name) first time each map is entered
milestones = []            # (step, text)
prev = s0
party0 = len(prev.party)
badges0 = prev.badge_count
moves = 0
cp_before = set(h._reached_checkpoints)

for i in range(STEPS):
    # track progression checkpoints as a property of state
    h._check_checkpoint(prev)
    if prev.map_name not in [m for _, m in maps_order]:
        maps_order.append((i, prev.map_name))
    exp, new, a, r, bd, fired, mv = h.env_step(prev, task, h.epsilon)
    if mv:
        moves += 1
    # milestones
    if len(new.party) > len(prev.party):
        milestones.append((i, f"party grew to {len(new.party)} "
                              f"({'starter/catch' if party0 == 0 else 'catch'})"))
    if new.badge_count > prev.badge_count:
        milestones.append((i, f"BADGE earned -> {new.badge_count}"))
    newly = set(h._reached_checkpoints) - cp_before
    for cid in sorted(newly):
        name = next((c["name"] for c in CHECKPOINTS if c["id"] == cid), str(cid))
        milestones.append((i, f"checkpoint: {name}"))
    cp_before = set(h._reached_checkpoints)
    if i % CAP_EVERY == 0:
        try:
            frames.append(h.emulator._image.to_pil().convert("RGB").copy())
            # Save the GIF incrementally. The single-process watch has no
            # watchdog, and the trained policy sometimes walks into a native
            # mGBA hang (25 such were restarted during the 1M run); saving as we
            # go means a hang/kill still leaves the journey-so-far as a GIF.
            if len(frames) % 15 == 0 and len(frames) > 1:
                Path(GIF).parent.mkdir(parents=True, exist_ok=True)
                frames[0].save(GIF, save_all=True, append_images=frames[1:],
                               duration=140, loop=0)
        except Exception:
            pass
    prev = new

# ---- report ----
print("MAPS ENTERED (in order):")
for step, name in maps_order:
    print(f"  step {step:5d}: {name}")
print("\nMILESTONES:")
if milestones:
    for step, text in milestones:
        print(f"  step {step:5d}: {text}")
else:
    print("  (none - no catches, badges, or new checkpoints this run)")

sf = h.state_reader.read()
print(f"\nSUMMARY over {STEPS} steps:")
print(f"  distinct maps entered : {len(maps_order)}")
print(f"  checkpoints reached   : {sorted(h._reached_checkpoints)}")
print(f"  party {party0} -> {len(sf.party)}   badges {badges0} -> {sf.badge_count}")
print(f"  moved {moves}/{STEPS} steps ({100*moves//STEPS}%)")

if frames:
    Path(GIF).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(GIF, save_all=True, append_images=frames[1:], duration=140, loop=0)
    print(f"  GIF: {GIF} ({len(frames)} frames)")
h.emulator.close()
