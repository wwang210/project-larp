"""Characterise what actually predicts a FAILED move, so the frontier planner can
model walkability correctly. Drives the planner over Route 2 + the forest and, at
every step, records the attempt against all tile data.

Key control: pressing a direction you are NOT facing only TURNS (no step), so a
no-move there is meaningless. After any press you face that direction, so
facing_before == the previous press's direction. We therefore analyse only
FACING-ALIGNED presses (dir == prev_dir): a no-move there is a genuine block.

Prints, over the aligned presses: move-success rate grouped by (collision,
behavior, object-present), and dumps the anomalies (blocked despite collision==0
and no object) with full tile data - the case the ledge/behavior theories failed
to explain.
"""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.frontier import FrontierPlanner, DIRS
from tesserack.state import Addresses

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 800

cfg = ExperimentConfig.from_file("configs/firered_pure_rl.json")
cfg.max_steps = STEPS
cfg.catch_when_rewarded = False
random.seed(0); np.random.seed(0)
h = Harness(cfg, enable_server=False)
emu = h.emulator
pl = FrontierPlanner()


def u32(a): return emu.read_u32(a)
def u16(a): return emu.read_u16(a)


GMH = Addresses.GMAPHEADER
OFF = Addresses.MAP_OFFSET
NUM_PRIM = 640
OBJ_BASE = 0x02036E38


def tile_data(x, y):
    layout = u32(GMH); prim = u32(layout + 0x10); sec = u32(layout + 0x14)
    pattr = u32(prim + 0x14); sattr = u32(sec + 0x14)
    vx = u32(Addresses.VMAP); vmap = u32(Addresses.VMAP + 8)
    e = u16(vmap + ((x + OFF) + (y + OFF) * vx) * 2)
    mid = e & 0x3FF
    coll = (e & 0x0C00) >> 10
    elev = (e & 0xF000) >> 12
    if mid < NUM_PRIM:
        attr = u32(pattr + mid * 4)
    else:
        attr = u32(sattr + (mid - NUM_PRIM) * 4)
    return mid, coll, elev, attr & 0x1FF, attr, e


def object_tiles():
    tiles = set()
    for i in range(1, 16):        # skip slot 0 (the player)
        o = OBJ_BASE + i * 0x24
        if emu.read_memory(o) & 1:
            tiles.add((u16(o + 0x10) - OFF, u16(o + 0x12) - OFF))
    return tiles


# dir -> success/fail grouped by (coll, beh, obj), plus anomaly dumps.
by_key = defaultdict(lambda: [0, 0])   # key -> [moved, blocked]
anomalies = []
prev_dir = None
prev = h.state_reader.read()

for i in range(STEPS):
    if h._handle_battle(prev):
        prev = h.state_reader.read()
    action = pl.act(prev, h.state_reader)
    if action in DIRS:
        dx, dy = DIRS[action]
        fx, fy = prev.player_x + dx, prev.player_y + dy
        aligned = (action == prev_dir)
        mid, coll, elev, beh, tattr, tentry = tile_data(fx, fy)
        obj = (fx, fy) in object_tiles()
        smid, scoll, selev, sbeh, sattr, sentry = tile_data(prev.player_x,
                                                            prev.player_y)
        emu.press(action, hold_frames=cfg.emulator.action_hold_frames,
                  release_frames=cfg.emulator.action_release_frames)
        nxt = h.state_reader.read()
        moved = (nxt.player_x, nxt.player_y) != (prev.player_x, prev.player_y)
        if aligned:
            key = (coll, beh, obj)
            by_key[key][0 if moved else 1] += 1
            if not moved and coll == 0 and not obj:
                anomalies.append((prev.map_name, (prev.player_x, prev.player_y),
                                  action, (fx, fy), tattr, sattr, sbeh, elev, selev))
        prev_dir = action
        prev = nxt
    else:
        emu.press("up", hold_frames=cfg.emulator.action_hold_frames,
                  release_frames=cfg.emulator.action_release_frames)
        prev = h.state_reader.read()

print(f"\n=== facing-aligned presses: move rate by (collision, behavior, object) ===")
print(f"{'coll':>4}{'beh':>6}{'obj':>6}{'moved':>7}{'blocked':>8}{'move%':>7}")
for key in sorted(by_key):
    mv, bl = by_key[key]
    tot = mv + bl
    print(f"{key[0]:>4}{key[1]:#06x}{str(key[2]):>6}{mv:>7}{bl:>8}{100*mv//max(tot,1):>6}%")

print(f"\n=== ANOMALIES (blocked, coll==0, no object) - full attrs: {len(anomalies)} ===")
seen = set()
for m, frm, act, tgt, tattr, sattr, sbeh, te, se in anomalies:
    k = (m, frm, act)
    if k in seen:
        continue
    seen.add(k)
    print(f"  {frm}->{tgt} {act:5s}: targetAttr={tattr:#010x} selfAttr={sattr:#010x} "
          f"selfBeh={sbeh:#05x} tElev={te} sElev={se}")
    if len(seen) >= 20:
        break
emu.close()
