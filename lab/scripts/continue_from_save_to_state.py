"""One-time bridge: turn a manually-played save (the .sav next to the ROM,
written by an in-game SAVE in a standalone mGBA session) into a raw
core-state dump this project's own tooling already loads reliably via
Emulator.load_state/config.emulator.save_state_path.

    python scripts/continue_from_save_to_state.py [output_path]

Runs and exits with a NON-ZERO code on failure - retry the WHOLE COMMAND from
the shell if it fails, do not wrap this in a Python-level subprocess/
multiprocessing retry loop. Why: Emulator.continue_from_title (title screen
-> CONTINUE, mashing through the "Previously on your quest..." recap) was
found live this session to occasionally native-crash the emulator core - a
real segfault, not a Python exception. The investigation trail (see
tesserack/emulator.py's own comments on continue_from_title for the full
story): running it at the top level of a fresh process succeeds most of the
time after a step(120) settle fix; wrapping the EXACT SAME call in a Python
multiprocessing subprocess - fork OR spawn context, both tried - crashed
13/13 and 8/8 respectively. No confirmed root cause (no gdb/core-dump tooling
in this environment), but the pattern is consistent enough to act on: run
this bare, at the top level, and if the whole process dies, just run the
command again - a genuinely fresh OS process each time is what actually
worked in testing, not anything Python's own subprocess machinery adds.

Example retry loop (bash):
    for i in 1 2 3 4 5 6; do
        python scripts/continue_from_save_to_state.py && break
        echo "attempt $i crashed, retrying..."
    done
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUTPUT = sys.argv[1] if len(sys.argv) > 1 else "data/firered_start_natural.state"


def main():
    from tesserack.emulator import Emulator
    from tesserack.state import StateReader

    emu = Emulator(rom_path="roms/Pokemon - FireRed.gba", headless=True, speed=0)
    sr = StateReader(emu)
    ok = emu.continue_from_title(state_reader=sr)
    if not ok:
        print("FAILED: continue_from_title returned False "
              "(did not reach the overworld within its press budget)")
        emu.close()
        sys.exit(1)

    st = sr.read()
    emu.save_state(OUTPUT)
    print(f"\nSUCCESS. Saved to {OUTPUT}")
    print(f"  map: {st.map_name}   badges: {st.badge_count}")
    print(f"  party: {[(p.species_name, p.level) for p in st.party]}")
    emu.close()


if __name__ == "__main__":
    main()
