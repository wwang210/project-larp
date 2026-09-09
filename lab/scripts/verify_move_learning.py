"""Replay saved learning prompts through the production handler.

Usage: python scripts/verify_move_learning.py OUT SAVE [SAVE ...]
Writes before/after movesets and reusable states; no replacement menu logic.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.emulator import Emulator
from tesserack.state import StateReader
from tesserack.battle import move_to_forget

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
e = Emulator('roms/Pokemon - FireRed.gba')
r = StateReader(e)
records = []
try:
    for filename in sys.argv[2:]:
        e.load_state(filename)
        before = [p.moves for p in r.read().party]
        handled = e.resolve_move_learning(
            lambda: move_to_forget(r.read().party[e.read_memory(0x0203B16C)]))
        after = [p.moves for p in r.read().party]
        record = dict(save=filename, handled=handled, before=before, after=after)
        records.append(record)
        print(json.dumps(record), flush=True)
        e.save_state(out / (Path(filename).stem + '.state'))
    (out / 'results.json').write_text(json.dumps(records, indent=2))
finally:
    e.close()
