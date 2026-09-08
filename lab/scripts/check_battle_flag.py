"""Compare the engine's gMain.inBattle bit with legacy scratch probes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
from tesserack.emulator import Emulator
from tesserack.state import StateReader
e=Emulator('roms/Pokemon - FireRed.gba')
out=Path('runs/battle_flag'); out.mkdir(exist_ok=True)
try:
    for i, name in enumerate(sys.argv[1:]):
        e.load_state(name); e.step(60)
        r=StateReader(e); s=r.read()
        print(name, s.location, 'legacy', s.in_battle,
              'engine', e.read_memory(0x03003529), flush=True)
        Image.fromarray(e.screenshot()).save(out/f'{i}.png')
finally:
    e.close()
