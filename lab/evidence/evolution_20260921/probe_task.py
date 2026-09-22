"""Locate gTasks + the evolution task on the real frozen states (read-only)."""
import sys, struct
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tesserack.emulator import Emulator
e = Emulator('roms/Pokemon - FireRed.gba')
try:
    for seed in ('7', '42'):
        e.load_state(f'runs/badge3_remeasure_20260921/{seed}/final.state'); e.step(2)
        iw = e.read_memory_range(0x03000000, 0x8000)
        for off in range(0, len(iw) - 40, 4):
            func, active = struct.unpack_from('<IB', iw, off)
            data = struct.unpack_from('<16h', iw, off + 8)
            if active == 1 and 0x08000000 <= func < 0x09000000 and data[0] == 15 and data[1] == 4 and data[9] == 1:
                addr = 0x03000000 + off
                print(f'seed {seed}: task @ {addr:#010x} func={func:#010x} data={data}', flush=True)
finally:
    e.close()
