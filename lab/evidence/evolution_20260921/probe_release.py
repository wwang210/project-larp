"""From the real frozen evolution state: directions vs A. Screenshots each arm."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PIL import Image
from tesserack.emulator import Emulator
from tesserack.state import StateReader
GMAIN, EVO_CB2 = 0x030030F0, 0x080CE711
out = Path(__file__).parent
e = Emulator('roms/Pokemon - FireRed.gba'); r = StateReader(e)
def show(tag):
    s = r.read()
    print(f'{tag:28} cb2={e.read_u32(GMAIN+4):#010x} inBattle={e.read_memory(0x03003529)&2} '
          f'{s.map_name} ({s.player_x},{s.player_y}) party={[(p.species_id,p.level) for p in s.party[:3]]}', flush=True)
try:
    for seed in ('7', '42'):
        src = f'runs/badge3_remeasure_20260921/{seed}/final.state'
        # arm 1: what navigation sends - directions only
        e.load_state(src); show(f'{seed} start')
        for d in ['up','down','left','right']*5:
            e.press(d, hold_frames=16, release_frames=6); e.step(16)
        show(f'{seed} after 20 directions')
        # arm 2: A presses, one at a time, until the scene exits
        e.load_state(src)
        for i in range(1, 13):
            e.press('a', hold_frames=16, release_frames=6); e.step(30)
            if e.read_u32(GMAIN+4) != EVO_CB2:
                e.step(120); show(f'{seed} left scene after {i} A'); break
        else:
            show(f'{seed} still in scene after 12 A')
        Image.fromarray(e.screenshot()).save(out / f'release_{seed}.png')
finally:
    e.close()
