"""Produce an outdoor starting save state for training runs.

The battery save leaves the player inside the Viridian Forest north entrance
gatehouse. A random policy cannot find the door out - measured: 700 steps, 200
of them moves, all inside that one room - so no landmark reward is reachable
and every run looks identical.

This walks deliberately to the gatehouse's Route 2 exit (coordinates from
pret/pokefirered) and saves the resulting outdoor state, which the config then
points at via emulator.save_state_path.

    python tools/make_start_state.py <rom> --out lab/data/firered_start.state
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lab"))

from tesserack.emulator import Emulator  # noqa: E402
from tesserack.state import StateReader  # noqa: E402

# data/maps/Route2_ViridianForest_NorthEntrance/map.json -> the Route 2 door
GATE_EXIT = (7, 1)


def clear_battle(emu, reader):
    """Flee any wild encounter. Route 2's north stretch is tall grass, and a
    battle freezes the player's coordinates while map_name still reads
    ROUTE 2 - which looks exactly like 'no player control'."""
    s = reader.read()
    if s.in_battle and s.can_flee:
        emu.escape_battle(
            is_in_battle=lambda: reader.read().in_battle,
            can_flee=lambda: reader.read().can_flee,
        )
        return True
    return False


def walk(emu, direction, times=1, reader=None):
    # hold_frames=16 is the only value that reliably moves exactly one tile.
    # Measured over 24 trials per setting in an open room: 16 moves one tile
    # 100% of the time, while 24 - the value this used to pass - moves zero
    # tiles 50% of the time and TWO tiles the other 50%, never one. A press
    # spanning the 16-frame walk cycle queues a second step.
    for _ in range(times):
        if reader is not None:
            clear_battle(emu, reader)
        emu.press("b", hold_frames=5, release_frames=4)   # clear any dialog
        emu.press(direction, hold_frames=16, release_frames=6)


def goto(emu, reader, tx, ty, limit=120):
    """Walk toward (tx, ty), switching axis when blocked.

    Deliberately simple: no pathfinding, just alternate the axis whenever a
    step fails to change position, which is enough for open interiors.
    """
    prefer_x = True
    for _ in range(limit):
        s = reader.read()
        if (s.player_x, s.player_y) == (tx, ty):
            return True
        dx, dy = tx - s.player_x, ty - s.player_y
        if (prefer_x and dx) or not dy:
            d = "right" if dx > 0 else "left" if dx < 0 else ("down" if dy > 0 else "up")
        else:
            d = "down" if dy > 0 else "up" if dy < 0 else ("right" if dx > 0 else "left")
        walk(emu, d, reader=reader)
        after = reader.read()
        if (after.player_x, after.player_y) == (s.player_x, s.player_y):
            prefer_x = not prefer_x  # blocked - try the other axis
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rom")
    ap.add_argument("--out", default="lab/data/firered_start.state")
    args = ap.parse_args()

    emu = Emulator(args.rom)
    reader = StateReader(emu)
    if not emu.boot_to_game(state_reader=reader):
        sys.exit("failed to reach the overworld")

    start = reader.read()
    print(f"booted at: {start.location}")

    if start.map_name != "ROUTE 2":
        goto(emu, reader, *GATE_EXIT)
        # Stepping onto the warp tile triggers the transition.
        for _ in range(6):
            walk(emu, "up", reader=reader)
            if reader.read().map_name != start.map_name:
                break
        emu.step(90)  # let the fade finish before capturing

    s = reader.read()
    print(f"now at   : {s.location}")
    if s.map_name == start.map_name:
        sys.exit("did not leave the starting map - not saving")

    # Step clear of the doorway before doing anything else. Arriving through a
    # warp leaves the player standing ON the return tile, so any movement test
    # that steps back walks straight into the building again.
    #
    # Route 2 lies NORTH of this gatehouse: measured, walking "down" from the
    # door tile re-enters it. Away is up.
    walk(emu, "up", 6, reader=reader)
    emu.step(30)
    s = reader.read()
    print(f"clear of door: {s.location}")
    if s.map_name != "ROUTE 2":
        sys.exit(f"walked back inside ({s.map_name}) - not saving")

    # Confirm the player actually has control here, so the checkpoint is not
    # captured mid-transition (a warp fade silently swallows all input).
    # Try every direction: this stretch of Route 2 is a narrow tree-lined
    # corridor, so lateral moves alone are often blocked.
    clear_battle(emu, reader)
    s = reader.read()
    before = (s.player_x, s.player_y)
    moved = False
    for d, back in (("up", "down"), ("down", "up"), ("left", "right"), ("right", "left")):
        walk(emu, d, 2, reader=reader)
        after = reader.read()
        if after.map_name != "ROUTE 2":
            sys.exit(f"warped away during the control check ({after.map_name})")
        if (after.player_x, after.player_y) != before:
            walk(emu, back, 2, reader=reader)
            moved = True
            break
    if not moved:
        sys.exit("no player control at destination - not saving")
    if reader.read().map_name != "ROUTE 2":
        sys.exit("left ROUTE 2 during the control check - not saving")

    # Do not save inside a battle. The control check above walks through tall
    # grass, so an encounter can trigger between the last clear_battle and
    # here - and that is exactly what the previously shipped start state
    # captured: in_battle=True, battle_type=4, lead Pokemon on 9 HP. Every run
    # from it opened by fleeing, and any direct movement test read as frozen,
    # because directional input drives the battle menu rather than the player.
    for attempt in range(10):
        s = reader.read()
        if not s.in_battle:
            break
        print(f"  in battle at save time (attempt {attempt + 1}) - escaping")
        emu.escape_battle(
            is_in_battle=lambda: reader.read().in_battle,
            can_flee=lambda: reader.read().can_flee,
        )
        emu.step(60)
    else:
        sys.exit("could not leave battle before saving - not saving")

    # The battle probes have a grace window, so give them time to settle and
    # then confirm on a fresh read rather than trusting the loop's last one.
    emu.step(90)
    s = reader.read()
    if s.in_battle:
        sys.exit("still in battle after escaping - not saving")

    # Prove the player can actually move from the tile being saved, in at
    # least one direction. A state that reads fine but cannot move is the
    # failure mode this whole tool exists to avoid.
    before = (s.player_x, s.player_y)
    can_move = False
    for d, back in (("up", "down"), ("down", "up"), ("left", "right"), ("right", "left")):
        walk(emu, d, reader=reader)
        after = reader.read()
        if (after.player_x, after.player_y) != before:
            walk(emu, back, reader=reader)
            can_move = True
            break
    if not can_move:
        sys.exit("player cannot move from the save tile - not saving")
    if reader.read().in_battle:
        sys.exit("battle started during the final move check - not saving")

    out = Path(__file__).resolve().parent.parent / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    emu.save_state(out)
    final = reader.read()
    print(f"saved    : {out}  ({out.stat().st_size} bytes)")
    print(f"state    : {final.location}  party={len(final.party)}  badges={final.badge_count}")


if __name__ == "__main__":
    main()
