"""Run a trained policy and measure REAL game progress (not just shaping reward),
and capture a GIF so we can actually watch it play.

    python scripts/progress_watch.py <policy.npz> [steps] [start_state] [out.gif]

Tracks, over one long episode at the training epsilon floor: maps entered (in
order), progression checkpoints reached, party growth (starter / catches),
badges, and movement. Emits a timeline of milestones, a summary, and a GIF.

WATCHDOG. The trained policy sometimes walks the game into a native mGBA hang
(25 such were restarted during the 1M-step training run). That hang is C code
holding the GIL inside `run_frame`, so an in-process thread or signal cannot
preempt it - the ONLY robust interrupt is to run the emulator in a child
process and kill it, exactly as the vectorized trainer does. So the episode
runs in a worker subprocess that streams progress events to this parent; the
parent watchdogs on event-silence, kills a hung worker, and retries a fresh
episode up to `--restarts` times (default 2). The report is built entirely from
the streamed events, so it survives a worker dying mid-run, and each attempt
saves its GIF incrementally - a hang still leaves the journey-so-far watchable.
"""
import sys
import time
import shutil
from pathlib import Path
from multiprocessing import Process, Queue, get_context
from queue import Empty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

WEIGHTS = sys.argv[1]
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
STATE = sys.argv[3] if len(sys.argv) > 3 else None
GIF = sys.argv[4] if len(sys.argv) > 4 else "runs/watch.gif"

# Kill + retry a worker that has streamed no event for this long. A normal step
# is far under a second even through a battle; tens of seconds of total silence
# means a native hang, not slow progress.
HANG_TIMEOUT = float(sys.argv[5]) if len(sys.argv) > 5 else 45.0
MAX_RESTARTS = int(sys.argv[6]) if len(sys.argv) > 6 else 2


def _worker(weights, steps, state, gif_tmp, event_q):
    """One episode, in its own process. Streams progress events to the parent
    and saves the GIF incrementally. Mirrors the serial watch loop exactly - it
    calls `Harness.env_step`, the same method training uses, so progression and
    reward handling cannot drift."""
    import random
    import numpy as np
    from tesserack.config import ExperimentConfig, CHECKPOINTS
    from tesserack.harness import Harness

    cfg = ExperimentConfig.from_file("configs/firered_pure_rl.json")
    if state:
        cfg.emulator.save_state_path = state
    cfg.max_steps = steps
    cfg.save_checkpoints = False
    cfg.policy.epsilon_start = 0.05
    cfg.policy.epsilon_end = 0.05

    random.seed(0); np.random.seed(0)
    h = Harness(cfg, enable_server=False)
    h.policy.load(weights)
    h.epsilon = 0.05
    task = h._dummy_task()

    s0 = h.state_reader.read()
    event_q.put(("start", {
        "map": s0.map_name, "party": len(s0.party), "badges": s0.badge_count,
        "state_dim": h.policy.state_dim,
        "collision": h.policy.use_collision_grid,
        "visited": h.policy.use_visited_grid,
        "bearing": h.policy.use_goal_bearing,
    }))

    frames = []
    CAP_EVERY = max(1, steps // 250)   # ~250 frames across the whole run
    seen_maps = set()
    prev = s0
    party0 = len(prev.party)
    badges0 = prev.badge_count
    moves = 0
    cp_before = set(h._reached_checkpoints)

    # Test hook: deterministically simulate a native hang so the parent's
    # watchdog (kill + retry) can be exercised without waiting for a real one.
    import os as _os
    _hang_at = int(_os.environ["TESSERACK_WATCH_TEST_HANG"]) \
        if _os.environ.get("TESSERACK_WATCH_TEST_HANG") else None

    for i in range(steps):
        if _hang_at is not None and i >= _hang_at:
            while True:
                time.sleep(3600)   # wedge, exactly like a stuck run_frame
        h._check_checkpoint(prev)
        if prev.map_name not in seen_maps:
            seen_maps.add(prev.map_name)
            event_q.put(("map", i, prev.map_name))
        exp, new, a, r, bd, fired, mv = h.env_step(prev, task, h.epsilon)
        if mv:
            moves += 1
        if len(new.party) > len(prev.party):
            event_q.put(("milestone", i, f"party grew to {len(new.party)} "
                         f"({'starter/catch' if party0 == 0 else 'catch'})"))
        if new.badge_count > prev.badge_count:
            event_q.put(("milestone", i, f"BADGE earned -> {new.badge_count}"))
        newly = set(h._reached_checkpoints) - cp_before
        for cid in sorted(newly):
            name = next((c["name"] for c in CHECKPOINTS if c["id"] == cid), str(cid))
            event_q.put(("milestone", i, f"checkpoint: {name}"))
            event_q.put(("checkpoint", cid))
        cp_before = set(h._reached_checkpoints)
        if i % CAP_EVERY == 0:
            try:
                frames.append(h.emulator._image.to_pil().convert("RGB").copy())
                if len(frames) % 15 == 0 and len(frames) > 1:
                    Path(gif_tmp).parent.mkdir(parents=True, exist_ok=True)
                    frames[0].save(gif_tmp, save_all=True,
                                   append_images=frames[1:], duration=140, loop=0)
            except Exception:
                pass
            # Heartbeat so the parent's watchdog can tell a slow-but-alive run
            # (many quiet steps between milestones) from a true native hang.
            event_q.put(("heartbeat", i))
        prev = new

    if frames:
        try:
            Path(gif_tmp).parent.mkdir(parents=True, exist_ok=True)
            frames[0].save(gif_tmp, save_all=True, append_images=frames[1:],
                           duration=140, loop=0)
        except Exception:
            pass
    sf = h.state_reader.read()
    event_q.put(("done", {
        "steps": steps, "party0": party0, "badges0": badges0,
        "party_final": len(sf.party), "badges_final": sf.badge_count,
        "moves": moves, "frames": len(frames),
    }))
    h.emulator.close()


def _run_attempt(attempt, gif_tmp):
    """Launch one worker and supervise it. Returns a result dict built from the
    streamed events, with `hung=True` if the watchdog had to kill it."""
    ctx = get_context("fork")   # Linux container; fork keeps worker launch cheap
    event_q = ctx.Queue()
    proc = ctx.Process(target=_worker,
                       args=(WEIGHTS, STEPS, STATE, gif_tmp, event_q),
                       daemon=True)
    proc.start()

    res = {"maps_order": [], "milestones": [], "checkpoints": set(),
           "summary": None, "last_step": 0, "hung": False, "start": None}
    last_seen = time.time()
    while True:
        try:
            msg = event_q.get(timeout=1.0)
        except Empty:
            if not proc.is_alive():
                break
            # Building the Harness + loading the save state is silent for a few
            # seconds before the first event; don't mistake a slow boot for a
            # hang, so allow a longer grace until the worker has reported in.
            grace = HANG_TIMEOUT if res["start"] else max(HANG_TIMEOUT, 120.0)
            if time.time() - last_seen > grace:
                res["hung"] = True
                proc.terminate(); proc.join(timeout=3)
                if proc.is_alive():
                    proc.kill(); proc.join(timeout=3)
                break
            continue
        last_seen = time.time()
        kind = msg[0]
        if kind == "start":
            res["start"] = msg[1]
            s = msg[1]
            print(f"start: {s['map']}  party={s['party']}  badges={s['badges']}")
            print(f"policy: state_dim={s['state_dim']} collision={s['collision']} "
                  f"visited={s['visited']} bearing={s['bearing']}", flush=True)
        elif kind == "map":
            res["maps_order"].append((msg[1], msg[2]))
            res["last_step"] = msg[1]
            print(f"  step {msg[1]:5d}: entered {msg[2]}", flush=True)
        elif kind == "milestone":
            res["milestones"].append((msg[1], msg[2]))
            res["last_step"] = msg[1]
            print(f"  step {msg[1]:5d}: * {msg[2]}", flush=True)
        elif kind == "checkpoint":
            res["checkpoints"].add(msg[1])
        elif kind == "heartbeat":
            res["last_step"] = msg[1]
        elif kind == "done":
            res["summary"] = msg[1]
            res["last_step"] = msg[1]["steps"]
            break

    if proc.is_alive():
        proc.terminate(); proc.join(timeout=3)
    return res


def main():
    attempts = []
    gp = Path(GIF)
    for k in range(MAX_RESTARTS + 1):
        # Keep a real image extension - PIL picks the format from it.
        gif_tmp = str(gp.with_name(f"{gp.stem}.attempt{k}{gp.suffix or '.gif'}"))
        if k > 0:
            print(f"\n[WATCHDOG] worker hung; retrying episode "
                  f"(attempt {k + 1}/{MAX_RESTARTS + 1})...\n")
        res = _run_attempt(k, gif_tmp)
        res["gif_tmp"] = gif_tmp
        attempts.append(res)
        if not res["hung"]:
            break

    # The deepest episode wins the report: most checkpoints, then most steps.
    best = max(attempts, key=lambda r: (len(r["checkpoints"]), r["last_step"]))

    print("MAPS ENTERED (in order):")
    for step, name in best["maps_order"]:
        print(f"  step {step:5d}: {name}")
    print("\nMILESTONES:")
    if best["milestones"]:
        for step, text in best["milestones"]:
            print(f"  step {step:5d}: {text}")
    else:
        print("  (none - no catches, badges, or new checkpoints this run)")

    print(f"\nSUMMARY over {STEPS} steps:")
    print(f"  distinct maps entered : {len(best['maps_order'])}")
    print(f"  checkpoints reached   : {sorted(best['checkpoints'])}")
    if best["summary"]:
        sm = best["summary"]
        print(f"  party {sm['party0']} -> {sm['party_final']}   "
              f"badges {sm['badges0']} -> {sm['badges_final']}")
        print(f"  moved {sm['moves']}/{STEPS} steps "
              f"({100 * sm['moves'] // STEPS}%)")
    else:
        why = "emulator hang" if best["hung"] else "worker exited early"
        print(f"  (episode ended early at step {best['last_step']} - "
              f"{why}, no clean summary)")
    n_hangs = sum(1 for a in attempts if a["hung"])
    if n_hangs:
        print(f"  emulator hangs this run: {n_hangs} "
              f"(watchdog killed + retried)")

    # Promote the best attempt's GIF to the requested path, drop the rest.
    best_tmp = Path(best["gif_tmp"])
    if best_tmp.exists():
        Path(GIF).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(best_tmp), GIF)
        print(f"  GIF: {GIF}")
    for a in attempts:
        p = Path(a["gif_tmp"])
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
