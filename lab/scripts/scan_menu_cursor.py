"""Locate a cursor by comparing controlled, visible menu movements."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.emulator import Emulator
e=Emulator('roms/Pokemon - FireRed.gba'); e.load_state(sys.argv[1]); e.step(60)
try:
    samples=[e.read_memory_range(0x02000000,0x40000)]
    for key in ('down','down','up'):
        e.press(key,8,12); e.step(60)
        samples.append(e.read_memory_range(0x02000000,0x40000))
    for i in range(0x40000):
        vals=[s[i] for s in samples]
        if vals in ([0,1,2,1],[1,2,3,2]):
            print(hex(0x02000000+i),vals)
finally: e.close()
