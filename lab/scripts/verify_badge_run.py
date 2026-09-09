"""Independently reload and verify a completed cold_bridge_check run.

Usage: python scripts/verify_badge_run.py RUN_DIRECTORY [RUN_DIRECTORY ...]
Only advances neutral frames; never sends gameplay inputs or edits game RAM.
"""
import json
import sys
from pathlib import Path

if len(sys.argv) < 2:
    sys.exit('Usage: verify_badge_run.py RUN_DIRECTORY [RUN_DIRECTORY ...]')

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
from tesserack.emulator import Emulator
from tesserack.state import StateReader

failed = False
for directory in sys.argv[1:]:
    out = Path(directory)
    e = Emulator('roms/Pokemon - FireRed.gba')
    try:
        e.load_state(out / 'final.state')
        reader = StateReader(e)
        before = reader.read()
        e.step(120)
        after = reader.read()
        verified = (before.badge_count == after.badge_count == 2
                    and not after.in_battle
                    and (after.map_bank, after.map_num) == (7, 5))
        result = dict(verified=verified, badges_before=before.badge_count,
                      badges_after=after.badge_count, location=after.location,
                      in_battle=after.in_battle,
                      party=[dict(species=p.species_name, level=p.level,
                                  hp=p.current_hp, max_hp=p.max_hp, moves=p.moves)
                             for p in after.party])
        (out / 'verification.json').write_text(json.dumps(result, indent=2))
        if verified:
            e.save_state(out / 'verified.state')
            Image.fromarray(e.screenshot()).save(out / 'verified.png')
        print(directory, json.dumps(result), flush=True)
        failed |= not verified
    finally:
        e.close()
sys.exit(1 if failed else 0)
