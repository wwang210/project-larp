"""Verify the production Cut menu executor against a saved game."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
from tesserack.emulator import Emulator
from tesserack.state import StateReader

e = Emulator('roms/Pokemon - FireRed.gba')
out = Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
try:
    e.load_state(sys.argv[1])
    e.step(60)
    reader = StateReader(e)
    before = reader.read()
    success = e.teach_cut_empty_slot(reader.read)
    after = reader.read()
    result = {'success': success, 'location': after.location,
              'before': [p.moves for p in before.party],
              'after': [p.moves for p in after.party]}
    print(json.dumps(result))
    out.with_suffix('.json').write_text(json.dumps(result, indent=2))
    e.save_state(out.with_suffix('.state'))
    Image.fromarray(e.screenshot()).save(out.with_suffix('.png'))
finally:
    e.close()
