"""Verify the VMap collision grid predicts real movement, and that the address
is stable (not DMA-relocated like the SaveBlock pointers).

Test: over a random walk, for each attempted step read the target neighbour's
collision bit BEFORE moving, then press the direction twice (so a step is
actually attempted regardless of facing) and see whether the player moved. A
correct collision grid means moved <=> neighbour collision == 0. Disagreements
are expected only where an NPC/object sits on a passable tile (objects are not
in the collision grid).
"""
import sys, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.emulator import Emulator
from tesserack.state import StateReader, Addresses

ROM = "roms/Pokemon - FireRed.gba"
VMAP = 0x03005040
MAP_OFFSET = 7
COLLISION_MASK = 0x0C00
DIRS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

def player_xy(emu):
    sb1 = emu.read_u32(Addresses.SAVEBLOCK1_PTR)
    return (emu.read_u16(sb1 + 0x00), emu.read_u16(sb1 + 0x02))

def vmap(emu):
    return emu.read_u32(VMAP), emu.read_u32(VMAP + 4), emu.read_u32(VMAP + 8)

def collision_at(emu, x, y):
    xs, ys, mp = vmap(emu)
    gx, gy = x + MAP_OFFSET, y + MAP_OFFSET
    if not (0 <= gx < xs and 0 <= gy < ys):
        return None
    e = emu.read_u16(mp + (gx + gy * xs) * 2)
    return (e & COLLISION_MASK) >> 10

emu = Emulator(ROM); emu.load_state("data/firered_newgame.state"); emu.step(60)
sr = StateReader(emu)

# --- address stability across frames ---
xs0 = emu.read_u32(VMAP)
stable = all(emu.read_u32(VMAP) == xs0 and (emu.step(1) or True) for _ in range(30))
print(f"VMap Xsize stable across 30 frames: {stable} (Xsize={xs0})")

# --- collision vs movement over a random walk ---
random.seed(0)
agree = disagree = 0
disagreements = []
for _ in range(60):
    x, y = player_xy(emu)
    d = random.choice(list(DIRS))
    dx, dy = DIRS[d]
    coll = collision_at(emu, x + dx, y + dy)
    if coll is None:
        continue
    predicted_open = (coll == 0)
    emu.press(d, hold_frames=16, release_frames=2)
    emu.press(d, hold_frames=16, release_frames=2)
    nx, ny = player_xy(emu)
    moved = (nx, ny) != (x, y)
    if moved == predicted_open:
        agree += 1
    else:
        disagree += 1
        disagreements.append((x, y, d, coll, moved))
    if sr.read().in_battle:
        emu.escape_battle(is_in_battle=lambda: sr.read().in_battle,
                          can_flee=lambda: sr.read().can_flee,
                          party_hp=lambda: [p.current_hp for p in sr.read().party])

total = agree + disagree
print(f"collision predicts movement: {agree}/{total} = {100*agree/max(total,1):.0f}% agreement")
for d in disagreements[:8]:
    print(f"  disagree: at {d[0],d[1]} dir={d[2]} coll={d[3]} moved={d[4]} (likely NPC/ledge)")
emu.close()
