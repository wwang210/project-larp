"""Produce a NEW GAME starting save state, outdoors in Pallet Town.

The shipped battery save is mid-game: 1 badge, a party of 5, and Brock already
beaten. That silently breaks the curriculum - CHECKPOINTS 1-7 are all already
satisfied at step 0, and PEWTER CITY's only Tier 3 objective ("defeat Brock")
can never fire. Training against it measures the wrong thing.

This boots the ROM with the cartridge save detached, mashes through the intro
to a fresh file, and walks out of the player's house so the agent starts in
the open. Starting indoors is not viable: a random policy does not find doors
(measured on the Viridian Forest gatehouse - 700 steps, 200 of them moves, all
inside one room), so an indoor start makes every run look identical.

It deliberately stops OUTSIDE, before the starter. Obtaining a Pokemon needs
real navigation to Oak's lab, which is checkpoint 1's job to reward, not this
script's job to skip.

    python tools/make_new_game_state.py <rom> --out lab/data/firered_newgame.state
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lab"))

from tesserack.emulator import Emulator  # noqa: E402
from tesserack.state import StateReader  # noqa: E402

DELTA = {"down": (0, 1), "left": (-1, 0), "right": (1, 0), "up": (0, -1)}
BACK = {"up": "down", "down": "up", "left": "right", "right": "left"}


def walk(emu, direction, times=1):
    for _ in range(times):
        emu.press("b", hold_frames=5, release_frames=4)  # clear any dialog
        emu.press(direction, hold_frames=16, release_frames=6)


def leave_map(emu, reader, limit=900):
    """Find this map's exit by depth-first search, and take it.

    Neither wandering nor hard-coded coordinates work here. 400 random steps
    in the 8x7 bedroom never found the staircase, and the warp tiles are not
    where a reading of the decomp's map.json suggests - the 2F staircase is
    entered by stepping RIGHT onto (11, 2), well outside the range a naive
    top-down column sweep even reaches.

    So the exit is discovered rather than assumed: step, note whether the map
    changed, and backtrack out of dead ends. Slow, but it runs once and it
    cannot silently rot the way a coordinate table does.
    """
    start = reader.read().map_name
    budget = [limit]

    def pos():
        s = reader.read()
        return (s.player_x, s.player_y)

    def step(d, attempts=4):
        """Move exactly one tile, retrying before believing a wall.

        hold_frames=16 is load-bearing. It moves exactly one tile 100% of the
        time; 24 moves ZERO tiles half the time and TWO the other half, never
        one. With 24 the search mis-attributes which tile it probed - it
        computes target = here + delta but actually lands two away - and then
        marks walkable floor as wall, permanently amputating part of the map.
        That is why this failed before the movement primitive was fixed.

        Retries remain because a press of a NEW direction only turns the
        character; the step comes on the next press.

        The B press clears dialogue: coming downstairs triggers Mom, and an
        open text box swallows movement entirely.
        """
        for _ in range(attempts):
            emu.press("b", hold_frames=5, release_frames=4)
            before = pos()
            emu.press(d, hold_frames=16, release_frames=6)
            if reader.read().map_name != start:
                return "warp"
            after = pos()
            if after != before:
                # A two-tile landing would break the caller's bookkeeping.
                # At hold=16 this should not happen; say so loudly if it does.
                if abs(after[0] - before[0]) + abs(after[1] - before[1]) > 1:
                    raise RuntimeError(
                        f"moved {before} -> {after} in one press; the movement "
                        f"primitive is not single-tile and the search is unsound"
                    )
                return "moved"
        return "blocked"

    # The arrival tile is pre-marked: warping in leaves the player standing on
    # the return warp, and stepping back onto it would bounce straight back.
    visited = {pos()}

    def dfs():
        for d in ("down", "left", "right", "up"):
            if budget[0] <= 0:
                return False
            here = pos()
            tgt = (here[0] + DELTA[d][0], here[1] + DELTA[d][1])
            if tgt in visited:
                continue
            budget[0] -= 1
            r = step(d)
            if r == "warp":
                return True
            visited.add(tgt if r == "blocked" else pos())
            if r == "blocked":
                continue
            if dfs():
                return True
            step(BACK[d])
        return False

    if dfs():
        emu.step(40)  # let the transition fade finish
        return reader.read().map_name
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rom")
    ap.add_argument("--out", default="lab/data/firered_newgame.state")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)

    # load_save=False is the whole point: with the .sav attached the game
    # resumes the mid-game file instead of offering a new one.
    emu = Emulator(args.rom, load_save=False)
    reader = StateReader(emu)
    if not emu.boot_to_game(state_reader=reader):
        sys.exit("failed to reach the overworld")

    s = reader.read()
    print(f"booted at   : {s.location}  party={len(s.party)} badges={s.badge_count}")

    # A genuinely new file has nothing in it. If either of these is non-zero
    # the cartridge save leaked in and the state is not a fresh start.
    if s.party:
        sys.exit(f"expected an empty party on a new game, got {len(s.party)}")
    if s.badge_count:
        sys.exit(f"expected 0 badges on a new game, got {s.badge_count}")

    seen = [s.map_name]
    for _ in range(4):
        if reader.read().map_name == "PALLET TOWN":
            break
        nxt = leave_map(emu, reader)
        if nxt is None:
            sys.exit(f"could not find an exit from {seen[-1]!r} (visited {seen})")
        seen.append(nxt)
        print(f"  left -> {nxt}")

    s = reader.read()
    if s.map_name != "PALLET TOWN":
        sys.exit(f"ended on {s.map_name!r}, not PALLET TOWN (visited {seen})")

    # Step clear of the doorway. Arriving through a warp leaves the player on
    # the return tile, so anything that steps back walks straight inside again.
    walk(emu, "down", 3)
    walk(emu, "left", 2)
    emu.step(30)
    if reader.read().map_name != "PALLET TOWN":
        sys.exit("walked back indoors - not saving")

    # Confirm real player control, so the state is not captured mid-transition
    # (a warp fade swallows input and looks identical to a frozen game).
    before = (reader.read().player_x, reader.read().player_y)
    moved = False
    for d, back in (("left", "right"), ("right", "left"), ("up", "down"), ("down", "up")):
        walk(emu, d, 2)
        after = reader.read()
        if after.map_name != "PALLET TOWN":
            sys.exit(f"warped away during the control check ({after.map_name})")
        if (after.player_x, after.player_y) != before:
            walk(emu, back, 2)
            moved = True
            break
    if not moved:
        sys.exit("no player control at destination - not saving")

    out = Path(__file__).resolve().parent.parent / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    emu.save_state(out)
    f = reader.read()
    print(f"saved       : {out} ({out.stat().st_size} bytes)")
    print(f"state       : {f.location}  party={len(f.party)}  badges={f.badge_count}")


if __name__ == "__main__":
    main()
