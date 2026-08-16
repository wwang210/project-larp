"""Step 1 of the throughput plan: the 5-minute frame-trim check.

Measures, all training-only, on the encounter-free Pallet Town corridor
(data/firered_newgame.state):

  A. Video render-skip speedup: run_frame() fps at frameskip 0 vs high, and
     with a dummy (null) video renderer.
  B. Movement reliability: tiles-moved-per-press distribution for several
     (hold, release, skip) settings, hold FIXED at 16. The method is validated
     against the known-good (16, 6, 4) which FIRERED.md measured as 100% 1-tile.
  C. Torn-read check: after each press, is the decrypted species in range and
     is the coordinate stable across two back-to-back reads (no tearing)?

Nothing here changes shipped config; it only measures.
"""
import sys, time
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tesserack.emulator import Emulator
from tesserack.state import StateReader

ROM = "roms/Pokemon - FireRed.gba"
STATE = "data/firered_newgame.state"

AXIS = {"up": ("y", -1), "down": ("y", +1), "left": ("x", -1), "right": ("x", +1)}
FLIP = {"up": "down", "down": "up", "left": "right", "right": "left"}


def get_xy(sr):
    s = sr.read()
    return s.player_x, s.player_y


def axis_val(sr, axis):
    x, y = get_xy(sr)
    return y if axis == "y" else x


# ---------------------------------------------------------------- Part A
def part_a():
    print("=" * 64)
    print("PART A - video render-skip speedup (raw run_frame fps)")
    print("=" * 64)
    N = 3000

    def bench(label, setup=None):
        emu = Emulator(ROM)
        emu.load_state(STATE)
        emu.step(60)
        if setup:
            setup(emu)
        t0 = time.perf_counter()
        for _ in range(N):
            emu.core.run_frame()
        dt = time.perf_counter() - t0
        fps = N / dt
        print(f"  {label:32s} {fps:8.1f} fps   ({dt*1000/N:.3f} ms/frame)")
        emu.close()
        return fps

    base = bench("frameskip=0 (baseline)")

    def fs(n):
        def _s(emu):
            emu.core._core.board  # noqa
            from mgba import ffi
            gba = ffi.cast("struct GBA *", emu.core._core.board)
            gba.video.frameskip = n
        return _s

    for n in (1, 3, 7, 15, 63):
        f = bench(f"video.frameskip={n}", fs(n))
        print(f"      -> {f/base:.2f}x vs baseline")

    # Dummy (null) renderer: no scanline drawing at all.
    def dummy(emu):
        from mgba import ffi, lib
        gba = ffi.cast("struct GBA *", emu.core._core.board)
        renderer = ffi.new("struct GBAVideoRenderer *")
        lib.GBAVideoDummyRendererCreate(renderer)
        lib.GBAVideoAssociateRenderer(ffi.addressof(gba.video), renderer)
        emu._dummy_renderer = renderer  # keep alive
    try:
        f = bench("dummy null renderer", dummy)
        print(f"      -> {f/base:.2f}x vs baseline")
    except Exception as e:
        print(f"  dummy renderer failed: {e!r}")
    print()


# ---------------------------------------------------------------- Part B/C
def bounce_walk(emu, sr, n_press, hold, release, skip, start_dir="down"):
    """Continuous walk that bounces off walls in the Pallet corridor, so the
    press cadence (and thus walk-cycle phase drift) is faithful to a real run.

    Returns (tile_counts, torn_species, coord_unstable, samples) where
    tile_counts is a Counter of |tiles moved| for each COUNTED press (wall and
    turn presses excluded), torn_species counts out-of-range species reads,
    coord_unstable counts back-to-back reads that disagree (tearing).
    """
    d = start_dir
    axis, sign = AXIS[d]
    # Establish facing with a throwaway press.
    emu.press(d, hold_frames=hold, release_frames=release, frame_skip=skip)

    counts = Counter()
    torn = 0
    unstable = 0
    counted = 0
    guard = 0
    prev = axis_val(sr, axis)

    while counted < n_press and guard < n_press * 6:
        guard += 1
        emu.press(d, hold_frames=hold, release_frames=release, frame_skip=skip)
        # Two back-to-back reads: same frame region, must agree if untorn.
        s1 = sr.read()
        s2 = sr.read()
        if (s1.player_x, s1.player_y) != (s2.player_x, s2.player_y):
            unstable += 1
        for p in s1.party:
            if not (1 <= p.species_id <= 412):
                torn += 1
        cur = s1.player_y if axis == "y" else s1.player_x
        moved = abs(cur - prev)

        if moved == 0:
            # Wall or timing miss? Confirm with one more press same direction.
            emu.press(d, hold_frames=hold, release_frames=release, frame_skip=skip)
            cur2 = axis_val(sr, axis)
            moved2 = abs(cur2 - cur)
            if moved2 == 0:
                # Confirmed wall: flip, throwaway turn press, don't count.
                d = FLIP[d]
                axis, sign = AXIS[d]
                emu.press(d, hold_frames=hold, release_frames=release, frame_skip=skip)
                prev = axis_val(sr, axis)
                continue
            else:
                # Genuine timing miss followed by a move.
                counts[0] += 1
                counts[min(moved2, 3)] += 1
                counted += 2
                prev = cur2
                continue

        counts[min(moved, 3)] += 1
        counted += 1
        prev = cur

    return counts, torn, unstable, counted


def part_bc():
    print("=" * 64)
    print("PART B/C - movement reliability + torn reads (hold FIXED 16)")
    print("=" * 64)
    settings = [
        (16, 6, 4, "baseline / known-good (FIRERED.md: 100% 1-tile)"),
        (16, 6, 0, "skip 4->0 only"),
        (16, 2, 4, "release 6->2 only"),
        (16, 2, 0, "PROPOSED TRIM (release 6->2, skip 4->0)"),
        (16, 2, 2, "middle ground"),
    ]
    N = 40
    for hold, rel, skip, note in settings:
        emu = Emulator(ROM)
        emu.load_state(STATE)
        emu.step(60)
        sr = StateReader(emu)
        counts, torn, unstable, counted = bounce_walk(emu, sr, N, hold, rel, skip)
        total = sum(counts.values()) or 1
        dist = ", ".join(f"{k}t:{100*v/total:4.0f}%" for k, v in sorted(counts.items()))
        period = hold + rel + skip
        print(f"\n  hold={hold} rel={rel} skip={skip}  (period={period}f)  {note}")
        print(f"    tiles/press over {counted} presses: {dist}")
        print(f"    torn species reads: {torn}    coord-unstable back-to-back: {unstable}")
        emu.close()
    print()


if __name__ == "__main__":
    part_a()
    part_bc()
