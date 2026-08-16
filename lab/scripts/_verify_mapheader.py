"""Verify gMapHeader @ 0x02036DFC: connection names make sense, the address is
stable (not DMA-relocated), and it updates when the map changes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.emulator import Emulator
from tesserack.state import StateReader, MAP_NAMES

ROM = "roms/Pokemon - FireRed.gba"
GMAPHEADER = 0x02036DFC
CONN_OFF = 0x0C
DIR = {1: "S", 2: "N", 3: "W", 4: "E", 5: "dive", 6: "emerge"}

def connections(emu):
    cptr = emu.read_u32(GMAPHEADER + CONN_OFF)
    if not (0x08000000 <= cptr < 0x0A000000):
        return []
    count = emu.read_u32(cptr)
    arr = emu.read_u32(cptr + 4)
    if not (1 <= count <= 12 and 0x08000000 <= arr < 0x0A000000):
        return []
    out = []
    for i in range(count):
        base = arr + i * 12
        d = emu.read_memory(base); bank = emu.read_memory(base + 8); num = emu.read_memory(base + 9)
        name = MAP_NAMES.get((bank, num), f"MAP {bank}.{num}")
        out.append((DIR.get(d, d), bank, num, name))
    return out

for state in ("data/firered_start.state", "data/firered_newgame.state"):
    emu = Emulator(ROM); emu.load_state(state); emu.step(60)
    sr = StateReader(emu); s = sr.read()
    print(f"\n{state}: {s.map_name} (bank={s.map_bank},num={s.map_num})")
    for d, b, n, name in connections(emu):
        print(f"    {d} -> ({b},{n}) {name}")
    # stability across frames
    v0 = emu.read_u32(GMAPHEADER + CONN_OFF)
    stable = all((emu.step(1) or True) and emu.read_u32(GMAPHEADER + CONN_OFF) == v0 for _ in range(30))
    print(f"    connections ptr stable across 30 frames: {stable}")
    emu.close()
