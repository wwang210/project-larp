"""Read gMain.callback1/callback2 on known states; find the evolution task."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tesserack.emulator import Emulator
GMAIN = 0x030030F0
states = {
  'evo_7':   'runs/badge3_remeasure_20260921/7/final.state',
  'evo_42':  'runs/badge3_remeasure_20260921/42/final.state',
  'battle':  'runs/b2f7_captured_20260912/game.state',
  'overworld': 'runs/badge3_remeasure_20260921/7/entered_1_3_2_8.state',
  'gym_2024': 'runs/badge3_remeasure_20260921/2024/final.state',
}
e = Emulator('roms/Pokemon - FireRed.gba')
try:
    for name, p in states.items():
        e.load_state(p); e.step(4)
        cb1, cb2 = e.read_u32(GMAIN), e.read_u32(GMAIN + 4)
        print(f'{name:10} cb1={cb1:#010x} cb2={cb2:#010x} inBattle={e.read_memory(0x03003529)&2}', flush=True)
finally:
    e.close()
