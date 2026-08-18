"""Drive FireRed with the FRONTIER PLANNER (no RL policy) and measure how far it
navigates - the classical-planning alternative to reward shaping.

    python scripts/frontier_run.py [steps] [seeds] [config]

For each seed it runs one episode from the Route-2 training start, choosing every
action with tesserack.frontier.FrontierPlanner (which paths over the RAM
collision grid toward the next forward map). Wild battles are auto-fled via the
harness so navigation continues. Reports the deepest map on the same forward
route measure_progress uses, so the number is directly comparable to the RL runs.

Parallel across seeds with the trainer's watchdog + a wall-clock cap, so a hung
emulator is killed and still reports its deepest reach.
"""
import sys
import time
from pathlib import Path
from multiprocessing import get_context
from queue import Empty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
CONFIG = sys.argv[3] if len(sys.argv) > 3 else "configs/firered_pure_rl.json"
BASE_SEED = 1000

HANG_TIMEOUT = 45.0
BOOT_GRACE = 150.0
WALL_CAP = 40 * 60.0
HEARTBEAT_EVERY = 100

FORWARD_ROUTE = [
    "ROUTE 2", "VIRIDIAN FOREST", "PEWTER CITY", "ROUTE 3",
    "MT MOON 1F", "CERULEAN CITY", "VERMILION CITY",
]


def _depth(maps):
    idx = -1
    for i, name in enumerate(FORWARD_ROUTE):
        if name in maps:
            idx = i
    return idx


def _episode(seed, steps, config, q):
    import random
    import numpy as np
    from tesserack.config import ExperimentConfig
    from tesserack.harness import Harness
    from tesserack.frontier import FrontierPlanner

    cfg = ExperimentConfig.from_file(config)
    cfg.max_steps = steps
    cfg.save_checkpoints = False
    cfg.seed = seed
    cfg.catch_when_rewarded = False    # flee wild battles; measure navigation

    random.seed(seed); np.random.seed(seed)
    h = Harness(cfg, enable_server=False)
    planner = FrontierPlanner()
    planner.load_cache()   # pure map topology - safe to reuse across seeds/runs
    q.put(("start", seed))

    def act_and_settle(action):
        """Press `action`, then POLL until the move registers or a frame budget
        elapses, returning the settled state. A tile step updates the player's
        RAM position ~16 frames after the walk starts, and that lag VARIES, so a
        fixed settle occasionally reads the pre-move tile - which the planner
        then learns as a false wall (the forest stall). Polling returns as soon
        as the position actually changes, making move-detection reliable."""
        before = (prev.player_x, prev.player_y)
        h.emulator.press(action, hold_frames=cfg.emulator.action_hold_frames,
                         release_frames=cfg.emulator.action_release_frames,
                         frame_skip=cfg.emulator.frame_skip)
        s = h.state_reader.read()
        for _ in range(6):                      # up to ~48 extra frames
            if (s.player_x, s.player_y) != before:
                break
            h.emulator.step(8)
            s = h.state_reader.read()
        return s

    seen = set()
    prev = h.state_reader.read()
    stuck = 0
    for i in range(steps):
        if h._handle_battle(prev):          # wild battles: auto-flee
            prev = h.state_reader.read()
            q.put(("heartbeat", seed, i))   # a flee retry loop can itself take
                                             # a while - see the note below.
        # Trainer battles cannot be fled (bug catchers fill the forest) and end
        # in dialogs ("X fainted") the planner's directions-only act() cannot
        # get past - _handle_trainer_battle fights for real (type-effective
        # move choice, not a coin flip) and clears the outcome text itself.
        if prev.in_battle:
            prev = h._handle_trainer_battle(prev)
            stuck = 0
            # A real battle - selecting a move, sitting through the animation,
            # possibly retrying the menu sequence - can itself take well past
            # the watchdog's silence budget even though nothing is stuck; the
            # old A-mash never had this problem because it was instant. Emit a
            # heartbeat right after every one so a legitimately slow battle
            # cannot look identical to a hang between the ordinary once-per-
            # HEARTBEAT_EVERY beats below.
            q.put(("heartbeat", seed, i))
            continue
        if prev.map_name not in seen:
            seen.add(prev.map_name)
            q.put(("map", seed, i, prev.map_name))
        action = planner.act(prev, h.state_reader)
        nxt = act_and_settle(action or "up")
        # If frozen in place for a while off-battle, a dialog (a sign, or
        # battle-aftermath text a single A press did not fully clear - see
        # Harness._clear_stuck_dialog) is almost certainly up.
        if (nxt.player_x, nxt.player_y) == (prev.player_x, prev.player_y):
            stuck += 1
            if stuck >= 3:
                nxt = h._clear_stuck_dialog(nxt)
                stuck = 0
                q.put(("heartbeat", seed, i))   # same reasoning as above
        else:
            stuck = 0
        prev = nxt
        if i % HEARTBEAT_EVERY == 0:
            q.put(("heartbeat", seed, i))
    q.put(("done", seed, {"maps": len(seen)}))
    planner.save_cache()
    h.emulator.close()


def _run(seed):
    ctx = get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_episode, args=(seed, STEPS, CONFIG, q), daemon=True)
    p.start()
    res = {"seed": seed, "maps": [], "last_step": 0, "hung": False,
           "booted": False, "summary": None}
    last = time.time()
    while True:
        try:
            msg = q.get(timeout=1.0)
        except Empty:
            if not p.is_alive():
                break
            grace = HANG_TIMEOUT if res["booted"] else BOOT_GRACE
            if time.time() - last > grace:
                res["hung"] = True
                p.terminate(); p.join(timeout=3)
                if p.is_alive():
                    p.kill(); p.join(timeout=3)
                break
            continue
        last = time.time()
        kind = msg[0]
        if kind == "start":
            res["booted"] = True
        elif kind == "map":
            res["maps"].append((msg[2], msg[3]))
            res["last_step"] = msg[2]
            print(f"  [s{msg[1]}] step {msg[2]:5d}: {msg[3]}", flush=True)
        elif kind == "heartbeat":
            res["last_step"] = msg[2]
        elif kind == "done":
            res["summary"] = msg[2]
            break
    if p.is_alive():
        p.terminate(); p.join(timeout=3)
    return res


def main():
    print(f"FRONTIER PLANNER   config: {CONFIG}")
    print(f"{SEEDS} seed(s), {STEPS} steps each, from Route 2\n", flush=True)
    results = []
    t0 = time.time()
    for s in range(BASE_SEED, BASE_SEED + SEEDS):
        if time.time() - t0 > WALL_CAP:
            break
        results.append(_run(s))

    print("\n" + "=" * 60)
    print(f"{'seed':>6}  {'deepest forward map':<22}{'maps':>6}{'steps':>7}")
    depths = []
    for r in results:
        names = {m for _, m in r["maps"]}
        d = _depth(names)
        depths.append(d)
        label = FORWARD_ROUTE[d] if d >= 0 else "(pre-Route 2)"
        flag = "  HUNG" if r["hung"] and r["summary"] is None else ""
        print(f"{r['seed']:>6}  {label:<22}{len(r['maps']):>6}{r['last_step']:>7}{flag}")
    if depths:
        best = max(depths)
        print(f"\nmean depth {sum(depths)/len(depths):+.2f}  "
              f"best {FORWARD_ROUTE[best] if best >= 0 else '-'}  "
              f"per-seed {[FORWARD_ROUTE[d] if d >= 0 else '-' for d in depths]}")
    print(f"\nForward route: {FORWARD_ROUTE}")


if __name__ == "__main__":
    main()
