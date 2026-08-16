"""Follow-up to _frame_trim_check.py, closing two gaps:
  1. Larger movement sample (Pallet corridor, party=0).
  2. Torn-read / coord-stability check on a state that ACTUALLY has a party
     (firered_start.state, Route 2, party 5) at the trimmed cadence - the
     newgame state has 0 party so its species-tear check tested nothing.
"""
import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tesserack.emulator import Emulator
from tesserack.state import StateReader

ROM = "roms/Pokemon - FireRed.gba"

# reuse the validated bounce_walk
from _frame_trim_check import bounce_walk


def big_movement():
    print("=" * 64)
    print("Large-sample movement (Pallet corridor)")
    print("=" * 64)
    for hold, rel, skip in [(16, 6, 4), (16, 2, 0)]:
        emu = Emulator(ROM); emu.load_state("data/firered_newgame.state"); emu.step(60)
        sr = StateReader(emu)
        counts, torn, unstable, counted = bounce_walk(emu, sr, 200, hold, rel, skip)
        total = sum(counts.values()) or 1
        dist = ", ".join(f"{k}t:{100*v/total:5.1f}%" for k, v in sorted(counts.items()))
        print(f"  hold={hold} rel={rel} skip={skip}: {counted} presses -> {dist} "
              f"| torn={torn} unstable={unstable}")
        emu.close()


def party_torn_check():
    print("=" * 64)
    print("Torn-read check on party=5 state (Route 2) at trimmed cadence 16/2/0")
    print("=" * 64)
    emu = Emulator(ROM); emu.load_state("data/firered_start.state"); emu.step(60)
    sr = StateReader(emu)
    s0 = sr.read()
    print(f"  start: {s0.map_name} party={len(s0.party)} "
          f"species={[p.species_id for p in s0.party]} levels={[p.level for p in s0.party]}")

    torn = 0
    unstable = 0
    battles = 0
    reads = 0
    dirs = ["up", "down", "left", "right"]
    for i in range(200):
        d = dirs[i % 4]
        emu.press(d, hold_frames=16, release_frames=2, frame_skip=0)
        s1 = sr.read(); s2 = sr.read()
        reads += 1
        if s1.in_battle:
            battles += 1
            # flee so we keep moving and keep reading the overworld party
            emu.escape_battle(
                is_in_battle=lambda: sr.read().in_battle,
                can_flee=lambda: sr.read().can_flee,
                party_hp=lambda: [p.current_hp for p in sr.read().party],
            )
            continue
        if len(s1.party) != len(s2.party) or \
           [p.species_id for p in s1.party] != [p.species_id for p in s2.party]:
            unstable += 1
        for p in s1.party:
            if not (1 <= p.species_id <= 412):
                torn += 1
    print(f"  over {reads} press+double-read cycles ({battles} battles fled):")
    print(f"    out-of-range species: {torn}")
    print(f"    party read unstable back-to-back: {unstable}")
    sf = sr.read()
    print(f"  end party species={[p.species_id for p in sf.party]} (sane if all 1..251)")
    emu.close()


if __name__ == "__main__":
    big_movement()
    print()
    party_torn_check()
