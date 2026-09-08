"""Inspect individual menu inputs when developing a production executor."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.emulator import Emulator
from tesserack.state import StateReader
from PIL import Image
e=Emulator('roms/Pokemon - FireRed.gba'); e.load_state(sys.argv[1]); e.step(60)
out=Path(sys.argv[2]); out.parent.mkdir(parents=True,exist_ok=True)
try:
    for key in sys.argv[3:]:
        e.press(key,hold_frames=8,release_frames=12); e.step(100)
    reader=StateReader(e); s=reader.read()
    print(s.location, s.party_summary(), 'battle',s.in_battle,'engine',e.read_memory(0x03003529),
          'callback2',hex(e.read_u32(0x030030F4)), 'party_cursor',e.read_memory(0x0203B0A9),
          'party_type', e.read_memory(0x0203B0A8), 'start_cursor',e.read_memory(0x020370F4))
    print('template3',reader.read_object_template(3), 'events',hex(e.read_u32(0x02036dfc+4)),
          'objects',reader.read_object_events(True), 'moves', [p.moves for p in s.party])
    e.save_state(out.with_suffix('.state'))
    Image.fromarray(e.screenshot()).save(out.with_suffix('.png'))
finally:
    e.close()
