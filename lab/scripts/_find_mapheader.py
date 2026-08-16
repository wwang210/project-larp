"""Locate FireRed's gMapHeader in RAM and read the current map's CONNECTIONS
(for the goal-bearing feature: which direction leads to which neighbouring map).

Decomp (global.fieldmap.h):
  struct MapHeader { MapLayout* layout@0; MapEvents* events@4; u8* scripts@8;
                     MapConnections* connections@0xC; u16 music@0x10; ... }
  struct MapConnections { s32 count; MapConnection* connections; }
  struct MapConnection { u8 direction; u32 offset; u8 mapGroup; u8 mapNum; } (12B)
Connection direction: 1=S 2=N 3=W 4=E (Gen-3 CONNECTION_* constants).

gMapHeader is a struct in RAM whose first fields are ROM pointers (0x08.. ROM).
Scan for >=3 consecutive ROM pointers, then validate: deref connections and
check the entries have sane direction 1-6 and plausible bank/num, and print them
so we can confirm they match the current map's real neighbours.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.emulator import Emulator
from tesserack.state import StateReader

ROM = "roms/Pokemon - FireRed.gba"
DIR = {1: "S", 2: "N", 3: "W", 4: "E", 5: "dive", 6: "emerge"}

def is_rom(p):
    return 0x08000000 <= p < 0x0A000000

def read_connections(emu, conns_ptr):
    """conns_ptr -> struct MapConnections {s32 count; MapConnection* arr}."""
    count = emu.read_u32(conns_ptr)
    arr = emu.read_u32(conns_ptr + 4)
    if not (1 <= count <= 12 and is_rom(arr)):
        return None
    out = []
    for i in range(count):
        base = arr + i * 12
        d = emu.read_memory(base)
        bank = emu.read_memory(base + 8)
        num = emu.read_memory(base + 9)
        if d not in DIR:
            return None
        out.append((d, bank, num))
    return out

emu = Emulator(ROM); emu.load_state("data/firered_start.state"); emu.step(60)
sr = StateReader(emu)
s = sr.read()
print(f"current map: {s.map_name} (bank={s.map_bank}, num={s.map_num})")

found = []
for lo, hi in [(0x03000000, 0x03008000), (0x02000000, 0x02040000)]:
    for a in range(lo, hi - 0x20, 4):
        # need ROM pointers at +0x00, +0x04, +0x08 (layout/events/scripts)
        if not (is_rom(emu.read_u32(a)) and is_rom(emu.read_u32(a + 4))
                and is_rom(emu.read_u32(a + 8))):
            continue
        conns_ptr = emu.read_u32(a + 0x0C)
        if conns_ptr == 0 or not is_rom(conns_ptr):
            continue
        conns = read_connections(emu, conns_ptr)
        if conns:
            found.append((a, conns))

print(f"{len(found)} candidate gMapHeader(s) with valid connections:")
for a, conns in found[:8]:
    pretty = ", ".join(f"{DIR[d]}->({b},{n})" for d, b, n in conns)
    print(f"  @0x{a:08X}: {pretty}")
emu.close()
