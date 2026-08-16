"""Vectorized (multiprocess) training - throughput lever 1, async edition.

Emulation is the entire bottleneck and mGBA's `run_frame` is single-threaded C
that holds the GIL, so Python threads cannot parallelize it. This runs N worker
PROCESSES, each owning its own emulator, and pools their experience into ONE
central learner that trains the single policy exactly as the serial harness does.

WHY ASYNC (and not a synchronous barrier). The first cut collected in rounds:
broadcast weights, wait for ALL N workers to finish K steps, then train. That
measured a clean 6-7x on the encounter-free Pallet corridor - and then FELL
OVER on the real Route 2 workload, to 4.7 steps/sec (worse than one serial
process) with an eventual total freeze. Two reasons, both invisible to a
battle-free bench:

  * Battles cost 35-120x a normal step (escape ~950 frames, a stuck escape
    ~3500). Under a barrier the whole round waits on the unluckiest worker, so
    one battle-bound worker idles the other nine every round.
  * A single worker that hangs (observed: one worker spun at 100% CPU for 4h,
    almost certainly native mGBA looping on a pathological state) freezes the
    barrier forever - there was no timeout.

So collection is now ASYNCHRONOUS. Each worker loops on its own, pulling the
latest weights when they arrive and pushing fixed-size experience CHUNKS to a
shared queue. The learner drains whatever is there and trains on it; it never
waits for a specific worker, so a slow (battle-bound) worker simply contributes
fewer chunks while the fast ones keep streaming. A WATCHDOG restarts any worker
that has gone silent longer than `hang_timeout` (robust whether the stall is
native or Python), and each worker arms `faulthandler` around every chunk so a
real stall prints its traceback before the watchdog kills it.

Faithfulness is unchanged: the worker calls `Harness.env_step`, the SAME method
the serial loop uses, so battle handling and the reward window cannot drift. The
worker only ever acts; the learner alone owns the replay buffer and every
gradient update via the unchanged `PolicyNetwork.train_step`.
"""

import os
import time
import traceback
import multiprocessing as mp
from pathlib import Path
from queue import Empty
from typing import Optional

from .config import ExperimentConfig
from .policy import PolicyNetwork


# ----------------------------------------------------------------- worker

def _worker_loop(worker_id: int, config_dict: dict, scratch_dir: str,
                 base_seed: int, chunk: int, fault_timeout: float,
                 cmd_q, result_q):
    """One actor process: build a headless Harness, then stream experience.

    Pulls the newest (weights, epsilon) off cmd_q when present, runs `chunk`
    env_steps, and pushes them to result_q. `faulthandler` is armed around each
    chunk: if a chunk wedges (the 4-hour hang), it dumps a traceback naming the
    exact frame - even inside native run_frame - before the learner's watchdog
    terminates this process.
    """
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    import faulthandler
    faulthandler.enable()

    from .harness import Harness

    cfg = ExperimentConfig.from_dict(config_dict)
    cfg.runs_dir = str(Path(scratch_dir) / f"w{worker_id}")
    cfg.save_checkpoints = False
    cfg.watch_fps = 0
    cfg.seed = base_seed + worker_id

    harness = Harness(cfg, enable_server=False)
    task = harness._dummy_task()
    state = harness.state_reader.read()
    epsilon = cfg.policy.epsilon_start
    save_state = cfg.emulator.save_state_path

    result_q.put(("ready", worker_id))

    while True:
        # Drain cmd_q non-blocking, keeping only the freshest weights/epsilon.
        try:
            while True:
                msg = cmd_q.get_nowait()
                if msg[0] == "stop":
                    harness.emulator.close()
                    return
                if msg[0] == "weights":
                    harness.policy.set_weights(msg[1])
                    epsilon = msg[2]
        except Empty:
            pass

        faulthandler.dump_traceback_later(fault_timeout, exit=False)
        try:
            exps = []
            reward_sum = 0.0
            moved_count = 0
            fired_count = 0
            maps = set()
            for _ in range(chunk):
                exp, state, action, reward, breakdown, fired, moved = harness.env_step(
                    state, task, epsilon
                )
                exps.append(exp)
                reward_sum += reward
                moved_count += int(moved)
                fired_count += len(fired)
                maps.add(state.map_name)
            # Mark the chunk boundary as an episode edge so the learner's
            # n-step returns truncate here instead of bleeding into whatever
            # other worker's chunk lands next to this one in the pooled buffer.
            # Harmless at n_step=1 (the return is a single step regardless).
            if exps:
                exps[-1].done = True
            faulthandler.cancel_dump_traceback_later()
        except Exception as e:
            # A crash (torn state, emulator error) must not silently kill the
            # worker and starve the learner. Recover by reloading the start
            # state and carrying on; the watchdog handles true hangs, this
            # handles exceptions.
            faulthandler.cancel_dump_traceback_later()
            traceback.print_exc()
            try:
                if save_state:
                    harness.emulator.load_state(save_state)
                    harness.emulator.step(60)
                state = harness.state_reader.read()
            except Exception:
                pass
            result_q.put(("error", worker_id, repr(e)))
            continue

        result_q.put((
            "batch", worker_id, exps,
            {
                "reward": reward_sum,
                "moved": moved_count,
                "fired": fired_count,
                "maps": maps,
                "checkpoints": set(harness._reached_checkpoints),
            },
        ))


# --------------------------------------------------------------- learner

class VectorizedTrainer:
    """Central learner coordinating N asynchronous actor processes."""

    def __init__(self, config: ExperimentConfig, num_workers: int,
                 chunk: int = 16, base_seed: int = 0,
                 hang_timeout: float = 60.0, broadcast_every: float = 2.0,
                 scratch_dir: Optional[str] = None):
        self.config = config
        self.num_workers = num_workers
        self.chunk = chunk
        self.base_seed = base_seed
        self.hang_timeout = hang_timeout
        self.broadcast_every = broadcast_every
        self.fault_timeout = max(15.0, hang_timeout - 5.0)
        self.scratch_dir = scratch_dir or os.environ.get(
            "TESSERACK_SCRATCH", "/tmp/tesserack_vec"
        )
        Path(self.scratch_dir).mkdir(parents=True, exist_ok=True)

        p = config.policy
        self.policy = PolicyNetwork(
            state_dim=p.state_dim, task_dim=p.task_dim, hidden_dim=p.hidden_dim,
            learning_rate=p.learning_rate,
            normalize_advantage=p.normalize_advantage,
            gamma=p.gamma, n_step=p.n_step,
            use_value_baseline=getattr(p, "use_value_baseline", False),
            value_coef=getattr(p, "value_coef", 0.5),
            use_collision_grid=getattr(p, "use_collision_grid", False),
            use_visited_grid=getattr(p, "use_visited_grid", False),
            use_goal_bearing=getattr(p, "use_goal_bearing", False),
        )
        if p.load_weights:
            self.policy.load(p.load_weights)

        self.epsilon = p.epsilon_start
        self.total_steps = 0
        self._ctx = mp.get_context("fork")
        self._result_q = None
        self._procs = {}
        self._cmd_qs = {}
        self._last_seen = {}
        self._restarts = {}
        # Aggregate metrics
        self.maps_visited: set[str] = set()
        self.checkpoints: set[int] = set()
        self.reward_total = 0.0
        self.moved_total = 0
        self.errors = 0

    # -- process lifecycle -------------------------------------------------

    def _start_worker(self, wid: int):
        cmd_q = self._ctx.Queue()
        proc = self._ctx.Process(
            target=_worker_loop,
            args=(wid, self.config.to_dict(), self.scratch_dir, self.base_seed,
                  self.chunk, self.fault_timeout, cmd_q, self._result_q),
            daemon=True,
        )
        proc.start()
        self._procs[wid] = proc
        self._cmd_qs[wid] = cmd_q
        self._last_seen[wid] = time.time()

    def _spawn_all(self):
        self._result_q = self._ctx.Queue()
        for wid in range(self.num_workers):
            self._start_worker(wid)
            self._restarts[wid] = 0
        # Wait for every worker to boot its emulator before timing / watchdog.
        ready = 0
        while ready < self.num_workers:
            msg = self._result_q.get()
            if msg[0] == "ready":
                ready += 1
        now = time.time()
        for wid in self._last_seen:
            self._last_seen[wid] = now
        self._broadcast_weights(force=True)

    def _restart_worker(self, wid: int):
        proc = self._procs.get(wid)
        if proc is not None:
            proc.terminate()
            proc.join(timeout=3)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=3)
        self._restarts[wid] += 1
        print(f"  [WATCHDOG] worker {wid} stalled > {self.hang_timeout:.0f}s "
              f"- restarted (restart #{self._restarts[wid]})")
        # A fresh cmd_q; the old one may hold weights the dead worker never read.
        self._start_worker(wid)
        # Wait for the replacement to boot, then hand it current weights.
        # (Its 'ready' is consumed here rather than in the main drain loop.)
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                msg = self._result_q.get(timeout=1.0)
            except Empty:
                continue
            if msg[0] == "ready" and msg[1] == wid:
                break
            # A late batch from another worker: account for it.
            self._ingest(msg)
        self._last_seen[wid] = time.time()
        self._cmd_qs[wid].put(("weights", self.policy.get_weights(), self.epsilon))

    def _shutdown(self):
        for wid, cmd_q in self._cmd_qs.items():
            try:
                cmd_q.put(("stop",))
            except Exception:
                pass
        for proc in self._procs.values():
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=3)
        # Detach every queue's feeder thread before exit. The learner keeps
        # broadcasting weights to each worker's cmd_q, so at process teardown a
        # cmd_q whose worker has stopped draining still holds undelivered
        # messages, and its feeder thread blocks FOREVER trying to flush them to
        # a pipe no one is reading - the process hangs at 0% CPU with its work
        # already done (policy saved). cancel_join_thread() discards that
        # buffered data (safe: we are shutting down) so the interpreter can exit.
        for q in list(self._cmd_qs.values()) + [self._result_q]:
            if q is not None:
                try:
                    q.cancel_join_thread()
                    q.close()
                except Exception:
                    pass
        self._procs, self._cmd_qs = {}, {}

    # -- collection --------------------------------------------------------

    def _broadcast_weights(self, force: bool = False):
        w = self.policy.get_weights()
        for cmd_q in self._cmd_qs.values():
            cmd_q.put(("weights", w, self.epsilon))

    def _ingest(self, msg) -> int:
        """Fold one queue message into the learner. Returns steps ingested."""
        tag = msg[0]
        if tag == "error":
            _, wid, err = msg
            self._last_seen[wid] = time.time()
            self.errors += 1
            print(f"  [WORKER {wid}] recovered from error: {err}")
            return 0
        if tag != "batch":
            return 0
        _, wid, exps, meta = msg
        self._last_seen[wid] = time.time()
        prev = self.total_steps
        for exp in exps:
            self.policy.store_experience(exp)
            self.total_steps += 1
        self.maps_visited |= meta["maps"]
        self.checkpoints |= meta["checkpoints"]
        self.reward_total += meta["reward"]
        self.moved_total += meta["moved"]

        te = self.config.policy.train_every
        n_train = (self.total_steps // te) - (prev // te)
        for _ in range(n_train):
            loss = self.policy.train_step(self.config.policy.batch_size)
            if loss is not None:
                self._last_loss = loss
        steps = self.total_steps - prev
        self.epsilon = max(
            self.config.policy.epsilon_end,
            self.epsilon * (self.config.policy.epsilon_decay ** steps),
        )
        return steps

    def _watchdog(self):
        now = time.time()
        for wid in list(self._procs.keys()):
            if now - self._last_seen[wid] > self.hang_timeout:
                self._restart_worker(wid)

    _last_loss = None

    def train(self, max_steps: int, progress_every: float = 5.0):
        self._spawn_all()
        try:
            t0 = time.perf_counter()
            last_print = t0
            last_bcast = time.time()
            while self.total_steps < max_steps:
                try:
                    msg = self._result_q.get(timeout=1.0)
                    self._ingest(msg)
                except Empty:
                    pass

                now = time.time()
                if now - last_bcast > self.broadcast_every:
                    self._broadcast_weights()
                    last_bcast = now
                self._watchdog()

                if time.perf_counter() - last_print > progress_every:
                    dt = time.perf_counter() - t0
                    sps = self.total_steps / dt if dt else 0
                    loss_s = (f"{self._last_loss:.3f}"
                              if self._last_loss is not None else "  -  ")
                    print(f"  steps={self.total_steps:7d}  eps={self.epsilon:.3f}  "
                          f"loss={loss_s}  {sps:6.1f} steps/s  "
                          f"maps={len(self.maps_visited)}  cp={sorted(self.checkpoints)}  "
                          f"restarts={sum(self._restarts.values())}")
                    last_print = time.perf_counter()
            dt = time.perf_counter() - t0
            return self.total_steps, dt
        finally:
            self._shutdown()

    def benchmark(self, seconds: float = 20.0):
        """Time-boxed throughput probe; excludes worker boot from timing."""
        self._spawn_all()
        try:
            t0 = time.perf_counter()
            last_bcast = time.time()
            while time.perf_counter() - t0 < seconds:
                try:
                    msg = self._result_q.get(timeout=1.0)
                    self._ingest(msg)
                except Empty:
                    pass
                now = time.time()
                if now - last_bcast > self.broadcast_every:
                    self._broadcast_weights()
                    last_bcast = now
                self._watchdog()
            dt = time.perf_counter() - t0
            return self.total_steps, dt, self.total_steps / dt
        finally:
            self._shutdown()

    def save_policy(self, path: str):
        self.policy.save(path)
