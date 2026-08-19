"""Run the GUIDE-READING BRIDGE: a small LLM reads the compiled guide, reads RAM
state, and issues one task at a time; NAVIGATE tasks are executed by the RAM-
grounded frontier planner (not the RL policy, which does not navigate
reliably); every other task type still falls back to the trained policy.

    python scripts/guide_bridge_run.py [steps] [config] [task_budget] [seed]

This is `agent_mode: hierarchical_llm` (tesserack.harness.Harness), run for real
against Ollama and the live emulator - not a mock. Requires Ollama reachable at
the config's llm.base_url (from inside the lab container that is normally
http://host.docker.internal:11434, i.e. Ollama running on the Windows host).

Runs the harness in a WORKER SUBPROCESS with a wall-clock watchdog: a native
mGBA hang or a stalled LLM call kills the run rather than hanging the tool
forever, matching the pattern used elsewhere in this project (progress_watch.py,
measure_progress.py) for the same reason - PolicyNetwork/Harness state can only
be interrupted by killing the process that owns it.
"""
import sys
import time
from pathlib import Path
from multiprocessing import get_context
from queue import Empty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
CONFIG = sys.argv[2] if len(sys.argv) > 2 else "configs/firered_llm.json"
TASK_BUDGET = int(sys.argv[3]) if len(sys.argv) > 3 else 150
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else None

# Generous: each LLM call is ~2-15s depending on the model, and the run may
# need several. This is a wall-clock ceiling for the WHOLE run, not per-call.
# Scales with `steps` since a multi-seed measurement run (thousands of steps)
# needs much longer than the short interactive checks this was sized for
# originally - a flat 15 min silently truncated anything past ~1000 steps.
#
# 3.0 s/step, raised from 1.2 after a 2000-step run was killed at ~1600.
# Seconds-per-step is NOT a constant: it rises as the agent gets further,
# because real battles cost 35-120x a walking step and deeper content has
# more of them. Measured ~1.5 s/step once trainer battles started being WON
# rather than hung (they used to burn the budget without ever resolving), and
# catching - now that it actually throws balls - is costlier still. 3.0 leaves
# real headroom for that trend; the cap exists to catch hangs, so overshooting
# it is much cheaper than truncating a good run.
WALL_CAP = max(15 * 60.0, STEPS * 3.0)


def _worker(config, steps, task_budget, seed, q):
    """Run the hierarchical-LLM harness for real, streaming task lifecycle and
    checkpoint events to the parent. Uses the SAME Harness.run() loop training
    does - no separate demo path to drift from the real thing."""
    from tesserack.config import ExperimentConfig
    from tesserack.harness import Harness
    from tesserack.tasks import TaskStatus

    cfg = ExperimentConfig.from_file(config)
    cfg.max_steps = steps
    cfg.task.default_budget = task_budget
    cfg.save_checkpoints = False
    if seed is not None:
        cfg.seed = seed

    h = Harness(cfg, enable_server=False)
    q.put(("start", {
        "config": config, "llm_model": cfg.llm.model,
        "llm_base_url": cfg.llm.base_url,
    }))

    # Wrap the two lifecycle hooks the harness already calls, so the parent
    # sees every task issued/resolved without touching Harness.run() itself.
    orig_get_next = h._get_next_task
    orig_exec = h._execute_task_step

    def get_next_task(state):
        before = h.current_task
        orig_get_next(state)
        t = h.current_task
        if t is not None and t is not before:
            q.put(("task_issued", h.total_steps, t.type.value, t.target, t.reason))

    def exec_step(state):
        t = h.current_task
        orig_exec(state)
        if t is not None and t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
            q.put(("task_done", h.total_steps, t.type.value, t.target,
                   t.status.value, t.steps_taken))

    h._get_next_task = get_next_task
    h._execute_task_step = exec_step

    cp_before = set()

    def check_checkpoint(state):
        h.__class__._check_checkpoint(h, state)
        newly = set(h._reached_checkpoints) - cp_before
        for cid in sorted(newly):
            q.put(("checkpoint", h.total_steps, cid))
        cp_before.clear()
        cp_before.update(h._reached_checkpoints)

    h._check_checkpoint = check_checkpoint

    # run() always closes the emulator on exit (any outcome), so the last state
    # for the summary has to be captured DURING the run, not read afterward.
    last_state = {}
    seen_maps = set()
    orig_read = h.state_reader.read

    def read():
        s = orig_read()
        last_state["s"] = s
        # Every map the run actually stood on, for the story-depth headline.
        # Collected here rather than from checkpoints because the checkpoint
        # ladder is not monotonic in progress (see config.STORY_ROUTE).
        seen_maps.add(s.map_name)
        return s

    h.state_reader.read = read

    h.run()
    s = last_state.get("s")
    from tesserack.config import STORY_ROUTE, story_depth
    depth, deepest = story_depth(seen_maps)
    q.put(("done", {
        "map": s.map_name if s else "?",
        "party": len(s.party) if s else 0,
        "badges": s.badge_count if s else 0,
        "steps": h.total_steps, "checkpoints": sorted(h._reached_checkpoints),
        "story_depth": depth, "deepest": deepest,
        "story_len": len(STORY_ROUTE),
    }))


def main():
    from tesserack.config import CHECKPOINTS
    cp_name = {c["id"]: c["name"] for c in CHECKPOINTS}

    ctx = get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(CONFIG, STEPS, TASK_BUDGET, SEED, q),
                    daemon=True)
    p.start()

    t0 = time.time()
    summary = None
    hung = False
    while True:
        try:
            msg = q.get(timeout=1.0)
        except Empty:
            if not p.is_alive():
                break
            if time.time() - t0 > WALL_CAP:
                hung = True
                p.terminate(); p.join(timeout=3)
                if p.is_alive():
                    p.kill(); p.join(timeout=3)
                break
            continue
        kind = msg[0]
        if kind == "start":
            info = msg[1]
            print(f"config: {info['config']}")
            print(f"LLM: {info['llm_model']} @ {info['llm_base_url']}\n",
                  flush=True)
        elif kind == "task_issued":
            _, step, ttype, target, reason = msg
            print(f"  [{step:4d}] LLM -> {ttype}: {target}"
                  f"{'  (' + reason + ')' if reason else ''}", flush=True)
        elif kind == "task_done":
            _, step, ttype, target, status, taken = msg
            print(f"  [{step:4d}]   {status.upper()} {ttype}: {target} "
                  f"({taken} steps)", flush=True)
        elif kind == "checkpoint":
            _, step, cid = msg
            print(f"  [{step:4d}] CHECKPOINT: {cp_name.get(cid, cid)}",
                  flush=True)
        elif kind == "done":
            summary = msg[1]
            break

    if p.is_alive():
        p.terminate(); p.join(timeout=3)

    print("\n" + "=" * 60)
    if hung:
        print(f"WALL-CLOCK CAP ({WALL_CAP/60:.0f} min) hit - killed the run.")
    if summary:
        # HEADLINE: how far along the story the run actually got. Deliberately
        # first and deliberately not reward - measured 2026-08-18, reward
        # ranked a run that reached Pewter + Route 3 (147) far BELOW one that
        # never left the Viridian area (513), because ~85% of it is tier-1
        # movement tests that wandering maximises. See config.STORY_ROUTE.
        depth = summary.get("story_depth", -1)
        if depth >= 0:
            print(f"STORY PROGRESS: {summary.get('deepest')} "
                  f"({depth + 1}/{summary.get('story_len')} of the route)")
        else:
            print("STORY PROGRESS: none of the story route reached")
        print(f"final: {summary['map']}  party={summary['party']}  "
              f"badges={summary['badges']}  steps={summary['steps']}")
        # Kept, but secondary and explicitly caveated: several of these are
        # satisfied by the save state rather than by the run (the natural
        # fixture credits "Defeat Brock" at step 2 from its existing badge).
        print(f"checkpoints reached (NOT all earned this run): "
              f"{[cp_name.get(c, c) for c in summary['checkpoints']]}")
    else:
        print("no summary - run ended before completion (hang or crash).")


if __name__ == "__main__":
    main()
