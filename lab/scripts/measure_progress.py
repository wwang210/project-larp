"""Measure how far a policy climbs the game-progression ladder - a distribution,
not the single seed-0 anecdote the watch script gives.

    python scripts/measure_progress.py <policy.npz> [steps] [seeds] [base_seed] [--catch]

Runs, in parallel, one episode per (arm, seed) for arm in {trained, untrained}
and seed in [base_seed, base_seed + seeds). Every episode starts from the
NEW-GAME state (Pallet Town, party 0, badges 0) at the training epsilon floor,
with training and experience storage off - the only variable is what the
weights learned. Paired by seed: the trained and untrained arms of one seed see
identical sampling noise.

Start is the ADOPTED training state (data/firered_start.state: Route 2, party
5, Boulder badge) - what the policy was trained on and what the handoff's
"trained reaches Pewter vs untrained reaches Forest" anecdote measured. Route 2
sits between Viridian and Pewter, so progress means how far NORTH/forward the
agent navigates. The headline metric is the deepest map on the canonical
FORWARD_ROUTE (Route 2 -> Viridian Forest -> Pewter -> Route 3 -> Mt Moon ->
Cerulean -> Vermilion); the CHECKPOINTS ladder is non-monotonic from a mid-game
start (cp7 "Defeat Brock" auto-credits just from starting with a badge), so a
map route is the clean measure. Distinct maps and final badges are also
reported - badges staying at 1 is the exploration-vs-purpose gap: the agent
reaches gym cities but does not battle its way to the next badge.

CATCHING IS OFF BY DEFAULT (--catch to enable). With catching on a single 250-
step window can take ~8 minutes (see eval_policy.py); off, wild battles auto-
flee and navigation is fast (hundreds of steps to Pewter).

Robustness mirrors the trainer: each episode is its own process; a parent
watchdog kills any that goes silent past the boot grace + hang timeout, and a
global wall-clock cap stops the whole run. Checkpoints/maps are STREAMED as they
happen, so a killed or capped episode still reports its deepest reach.
"""
import sys
import time
from pathlib import Path
from multiprocessing import get_context
from queue import Empty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

WEIGHTS = sys.argv[1]
FLAGS = [a for a in sys.argv[2:] if a.startswith("--")]
POS = [a for a in sys.argv[2:] if not a.startswith("--")]
STEPS = int(POS[0]) if len(POS) > 0 else 8000
SEEDS = int(POS[1]) if len(POS) > 1 else 3
BASE_SEED = int(POS[2]) if len(POS) > 2 else 1000
CATCH = "--catch" in FLAGS
# The config supplies the PERCEPTION pipeline (which features the harness
# populates). It must match the policy: a goal-bearing policy needs a config
# with use_goal_bearing so the harness fills state.bearing, else the feature
# reads zero and the policy runs blind on it (the same trap as eval_policy's
# fixed 64-dim base). Default is the adopted memory config.
CONFIG = next((f.split("=", 1)[1] for f in FLAGS if f.startswith("--config=")),
              "configs/firered_pure_rl.json")
# eps=0 (default) matches eval_policy / the +242.9 ladder and isolates the
# weights; eps=0.05 is the deployment floor (what the watch demo uses), which
# lets the policy escape greedy loops. The two answer different questions.
EPS = next((float(f.split("=", 1)[1]) for f in FLAGS if f.startswith("--eps=")),
           0.0)

HANG_TIMEOUT = 45.0        # silence past this (after boot) => kill
BOOT_GRACE = 150.0         # emulators booting in parallel are slow; be generous
WALL_CAP = 40 * 60.0       # whole-run wall-clock ceiling (seconds)
HEARTBEAT_EVERY = 100      # steps between liveness pings

# The canonical forward path from the Route-2 training start, in order. Names
# are exactly as StateReader reports them (taken from the verified map-based
# CHECKPOINTS). Depth = furthest index reached; that is the headline metric.
# THIS TOOL'S HISTORICAL ROUTE - deliberately kept explicit, and deliberately
# NOT the same list as config.STORY_ROUTE.
#
# It was briefly derived by slicing STORY_ROUTE, which was fine while the two
# agreed. They no longer do: STORY_ROUTE gained ROUTE 4 (verified from RAM to
# sit between ROUTE 3 and MT MOON 1F). Adopting that here would shift every
# index past ROUTE 3 by one, silently changing what a "depth 4" in this tool's
# ALREADY-WRITTEN reports means. This tool measures the frozen pure-RL thread,
# where those archived depths are the whole point, so it keeps its own list.
#
# Drift is still guarded: a test asserts this stays an in-order subsequence of
# STORY_ROUTE, so reordering the story trips it even though adding an
# intermediate map does not. Anything NEW should prefer config.story_depth,
# which reports a map NAME and so cannot be misread across list changes.
FORWARD_ROUTE = [
    "ROUTE 2", "VIRIDIAN FOREST", "PEWTER CITY", "ROUTE 3",
    "MT MOON 1F", "CERULEAN CITY", "VERMILION CITY",
]


def _forward_depth(maps):
    """Deepest FORWARD_ROUTE index among the maps entered (0-based), or -1."""
    idx = -1
    names = {m for _, m in maps}
    for i, name in enumerate(FORWARD_ROUTE):
        if name in names:
            idx = i
    return idx


def _episode(arm, weights, seed, steps, catch, eps, config, q):
    """One measurement episode in its own process. Streams progress events; runs
    the SAME env_step training uses, with storage/training off."""
    import random
    import numpy as np
    from tesserack.config import ExperimentConfig
    from tesserack.harness import Harness

    cfg = ExperimentConfig.from_file(config)
    # Keep the adopted config's start (data/firered_start.state: Route 2) - the
    # state the policy was trained on. Don't override it.
    cfg.max_steps = steps
    cfg.save_checkpoints = False
    cfg.seed = seed
    # eps=0 (default) matches eval_policy: the trajectory reflects the weights,
    # not exploration noise. Training and storage stay off; seed varies
    # encounter RNG so the arms remain a paired distribution.
    cfg.policy.epsilon_start = eps
    cfg.policy.epsilon_end = eps
    cfg.catch_when_rewarded = catch

    random.seed(seed); np.random.seed(seed)
    h = Harness(cfg, enable_server=False)
    if weights:
        h.policy.load(weights)
    h.epsilon = eps
    task = h._dummy_task()

    prev = h.state_reader.read()
    q.put(("start", arm, seed))
    seen_maps = set()
    moves = 0
    cp_before = set(h._reached_checkpoints)

    for i in range(steps):
        h._check_checkpoint(prev)
        if prev.map_name not in seen_maps:
            seen_maps.add(prev.map_name)
            q.put(("map", arm, seed, i, prev.map_name))
        exp, new, a, r, bd, fired, mv = h.env_step(prev, task, h.epsilon)
        if mv:
            moves += 1
        for cid in sorted(set(h._reached_checkpoints) - cp_before):
            q.put(("checkpoint", arm, seed, i, cid))
        cp_before = set(h._reached_checkpoints)
        if i % HEARTBEAT_EVERY == 0:
            q.put(("heartbeat", arm, seed, i))
        prev = new

    sf = h.state_reader.read()
    q.put(("result", arm, seed, {
        "steps": steps, "maps": len(seen_maps), "moves": moves,
        "party": len(sf.party), "badges": sf.badge_count,
    }))
    h.emulator.close()


def main():
    from tesserack.config import CHECKPOINTS
    cp_name = {c["id"]: c["name"] for c in CHECKPOINTS}

    ctx = get_context("fork")
    q = ctx.Queue()
    jobs = []
    for s in range(BASE_SEED, BASE_SEED + SEEDS):
        jobs.append(("untrained", None, s))
        jobs.append(("trained", WEIGHTS, s))

    procs = {}          # (arm, seed) -> process
    last_seen = {}      # (arm, seed) -> time
    res = {}            # (arm, seed) -> dict of accumulated progress
    for arm, w, s in jobs:
        key = (arm, s)
        p = ctx.Process(target=_episode,
                        args=(arm, w, s, STEPS, CATCH, EPS, CONFIG, q),
                        daemon=True)
        p.start()
        procs[key] = p
        last_seen[key] = time.time()
        res[key] = {"arm": arm, "seed": s, "checkpoints": set(),
                    "maps": [], "last_step": 0, "summary": None,
                    "hung": False, "booted": False}

    print(f"policy: {WEIGHTS}   config: {CONFIG}")
    print(f"{SEEDS} seed(s) x 2 arms, {STEPS} steps each, "
          f"catch={'on' if CATCH else 'off'}, eps={EPS}\n", flush=True)

    t0 = time.time()
    done = 0
    total = len(jobs)
    while done < total and time.time() - t0 < WALL_CAP:
        try:
            msg = q.get(timeout=1.0)
            kind = msg[0]
            key = (msg[1], msg[2])
            last_seen[key] = time.time()
            if kind == "start":
                res[key]["booted"] = True
            elif kind == "map":
                res[key]["maps"].append((msg[3], msg[4]))
                res[key]["last_step"] = msg[3]
            elif kind == "checkpoint":
                res[key]["checkpoints"].add(msg[4])
                res[key]["last_step"] = msg[3]
                print(f"  [{msg[1]:>9} s{msg[2]}] step {msg[3]:5d}: "
                      f"{cp_name.get(msg[4], msg[4])}", flush=True)
            elif kind == "heartbeat":
                res[key]["last_step"] = msg[3]
            elif kind == "result":
                res[key]["summary"] = msg[3]
                res[key]["last_step"] = msg[3]["steps"]
                done += 1
        except Empty:
            pass

        # Watchdog: kill episodes that have gone silent past their grace.
        now = time.time()
        for key, p in list(procs.items()):
            if res[key]["summary"] is not None:
                continue
            grace = HANG_TIMEOUT if res[key]["booted"] else BOOT_GRACE
            if p.is_alive() and now - last_seen[key] > grace:
                res[key]["hung"] = True
                p.terminate(); p.join(timeout=3)
                if p.is_alive():
                    p.kill(); p.join(timeout=3)
                print(f"  [WATCHDOG] {key[0]} s{key[1]} silent > {grace:.0f}s "
                      f"- killed (kept progress so far)", flush=True)
                done += 1
            elif not p.is_alive() and res[key]["summary"] is None \
                    and not res[key]["hung"]:
                # Exited without a result (crash) - stop waiting on it.
                res[key]["hung"] = True
                done += 1

    capped = time.time() - t0 >= WALL_CAP
    for p in procs.values():
        if p.is_alive():
            p.terminate(); p.join(timeout=3)
            if p.is_alive():
                p.kill()

    # ---- report ----
    def depth(r):
        return _forward_depth(r["maps"])

    def depth_label(d):
        return FORWARD_ROUTE[d] if d >= 0 else "(pre-Route 2)"

    print("\n" + "=" * 72)
    if capped:
        print(f"WALL-CLOCK CAP ({WALL_CAP/60:.0f} min) hit - "
              f"episodes report progress reached so far.")
    print(f"{'arm':>10}{'seed':>6}  {'deepest forward map':<22}"
          f"{'maps':>5}{'badges':>7}{'steps':>7}")
    for arm in ("untrained", "trained"):
        for s in range(BASE_SEED, BASE_SEED + SEEDS):
            r = res[(arm, s)]
            d = depth(r)
            badges = r["summary"]["badges"] if r["summary"] else "?"
            flag = "  HUNG" if r["hung"] and r["summary"] is None else ""
            print(f"{arm:>10}{s:>6}  {depth_label(d):<22}"
                  f"{len(r['maps']):>5}{str(badges):>7}{r['last_step']:>7}{flag}")

    print("\nPER-ARM (deepest forward map reached):")
    for arm in ("untrained", "trained"):
        vals = [depth(res[(arm, s)]) for s in range(BASE_SEED, BASE_SEED + SEEDS)]
        best = max(vals) if vals else -1
        mean = sum(vals) / len(vals) if vals else -1
        print(f"  {arm:>10}: mean depth {mean:+.2f}  best {depth_label(best)}  "
              f"per-seed {[depth_label(v) for v in vals]}")

    print("\nPAIRED gap (trained depth - untrained depth), by seed:")
    gaps = []
    for s in range(BASE_SEED, BASE_SEED + SEEDS):
        g = depth(res[("trained", s)]) - depth(res[("untrained", s)])
        gaps.append(g)
        print(f"  seed {s}: {g:+d}  "
              f"({depth_label(depth(res[('untrained', s)]))} -> "
              f"{depth_label(depth(res[('trained', s)]))})")
    if gaps:
        print(f"  mean paired gap: {sum(gaps)/len(gaps):+.2f} route-steps  "
              f"positive {sum(1 for g in gaps if g > 0)}/{len(gaps)}")

    print(f"\nNote: catching {'ON' if CATCH else 'OFF'}, start = Route 2 "
          f"(party 5, 1 badge). Forward route: {FORWARD_ROUTE}.")
    print("Badges staying at 1 across episodes is the exploration-vs-purpose "
          "gap: reaches gym cities, does not battle to the next badge.")


if __name__ == "__main__":
    main()
