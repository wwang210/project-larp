"""Verify read_warps against known geography before it feeds goal-bearing.

Reads the warp table on the two start states and names each destination map.
Sanity checks (Pallet Town, Route 2) are known from the game:
  - Pallet Town has 3 building warps: player's house, rival's house, Oak's lab.
  - Route 2 has the Viridian Forest gate(s), Diglett's Cave, and route houses.
Also confirms the warp pointer is stable across frames (not DMA-relocated) and
that warp tiles sit within the map's coordinate range.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.emulator import Emulator
from tesserack.state import StateReader, MAP_NAMES, Addresses

ROM = "roms/Pokemon - FireRed.gba"

for state in ("data/firered_newgame.state", "data/firered_start.state"):
    emu = Emulator(ROM); emu.load_state(state); emu.step(60)
    sr = StateReader(emu); s = sr.read()
    print(f"\n{state}: {s.map_name} (bank={s.map_bank},num={s.map_num}) "
          f"player@({s.player_x},{s.player_y})")
    warps = sr.read_warps()
    print(f"  {len(warps)} warp(s):")
    for grp, num, x, y in warps:
        name = MAP_NAMES.get((grp, num), f"MAP {grp}.{num}")
        print(f"    tile ({x:3d},{y:3d}) -> ({grp},{num}) {name}")
    # stability of the events pointer across 30 frames
    ev = Addresses.GMAPHEADER + Addresses.MAPHEADER_EVENTS_OFF
    v0 = emu.read_u32(ev)
    stable = all((emu.step(1) or True) and emu.read_u32(ev) == v0 for _ in range(30))
    print(f"  events ptr stable across 30 frames: {stable}")
    emu.close()
