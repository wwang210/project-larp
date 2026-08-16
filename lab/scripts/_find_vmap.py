"""Locate FireRed's VMap (struct BackupMapLayout) in RAM empirically, then read
the collision grid around the player.

VMap = { s32 Xsize; s32 Ysize; u16 *map; }  (decomp: include/global.fieldmap.h)
Each grid u16: metatile=bits0-9, collision=bits10-11 (0x0C00), elevation=bits12-15.
Player map (x,y) -> buffer index (x+MAP_OFFSET) + (y+MAP_OFFSET)*Xsize, OFFSET=7.

Rather than trust a published address (wrong twice before, per FIRERED.md), scan
IWRAM+EWRAM for a plausible {Xsize, Ysize, ewram_ptr} and validate that the tile
under the player decodes sanely.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.emulator import Emulator
from tesserack.state import StateReader, Addresses

ROM = "roms/Pokemon - FireRed.gba"
MAP_OFFSET = 7
COLLISION_MASK = 0x0C00
METATILE_MASK = 0x03FF

def player_xy(emu):
    sb1 = emu.read_u32(Addresses.SAVEBLOCK1_PTR)
    return (emu.read_u16(sb1 + 0x00), emu.read_u16(sb1 + 0x02))

def scan(emu, px, py):
    cands = []
    # IWRAM 0x03000000-0x03007FFF and EWRAM 0x02000000-0x0203FFFF
    regions = [(0x03000000, 0x03008000), (0x02000000, 0x02040000)]
    for lo, hi in regions:
        for a in range(lo, hi - 12, 4):
            xs = emu.read_u32(a)
            ys = emu.read_u32(a + 4)
            mp = emu.read_u32(a + 8)
            if not (10 <= xs <= 400 and 10 <= ys <= 400):
                continue
            if not (0x02000000 <= mp < 0x02040000):
                continue
            # dimensions must be big enough to contain the player's offset index
            gx, gy = px + MAP_OFFSET, py + MAP_OFFSET
            if gx >= xs or gy >= ys:
                continue
            idx = gx + gy * xs
            try:
                entry = emu.read_u16(mp + idx * 2)
            except Exception:
                continue
            meta = entry & METATILE_MASK
            coll = (entry & COLLISION_MASK) >> 10
            # the tile the player stands on must be passable (coll 0) and a real
            # metatile (not UNDEFINED 0x3FF)
            if coll == 0 and 0 < meta < 0x3FF:
                cands.append((a, xs, ys, mp, meta, coll))
    return cands

def show_grid(emu, a, xs, ys, mp, px, py, r=4):
    print(f"  collision grid around player ({px},{py})  [.=open #=blocked]:")
    for dy in range(-r, r + 1):
        row = []
        for dx in range(-r, r + 1):
            gx, gy = px + dx + MAP_OFFSET, py + dy + MAP_OFFSET
            if 0 <= gx < xs and 0 <= gy < ys:
                e = emu.read_u16(mp + (gx + gy * xs) * 2)
                c = (e & COLLISION_MASK) >> 10
                row.append("@" if (dx == 0 and dy == 0) else ("." if c == 0 else "#"))
            else:
                row.append(" ")
        print("   ", "".join(row))

for state in ("data/firered_newgame.state", "data/firered_start.state"):
    print(f"\n===== {state} =====")
    emu = Emulator(ROM); emu.load_state(state); emu.step(60)
    px, py = player_xy(emu)
    print(f"player at ({px},{py})")
    cands = scan(emu, px, py)
    print(f"{len(cands)} candidate VMap structs")
    for a, xs, ys, mp, meta, coll in cands[:6]:
        print(f"  @0x{a:08X}: Xsize={xs} Ysize={ys} map=0x{mp:08X} under-player meta={meta} coll={coll}")
    if cands:
        a, xs, ys, mp, *_ = cands[0]
        show_grid(emu, a, xs, ys, mp, px, py)
    emu.close()
