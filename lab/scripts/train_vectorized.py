"""Vectorized training + throughput benchmark (lever 1).

    # Scaling sweep: steps/sec vs number of parallel emulators
    python scripts/train_vectorized.py bench configs/firered_newgame.json \
        --workers 1,2,4,6,8,10,12 --seconds 15 --k 128

    # Real training run pooling N emulators into one learner
    python scripts/train_vectorized.py train configs/firered_newgame.json \
        --workers 8 --steps 200000 --k 64

The bench mode uses the encounter-free Pallet Town (newgame) state by default
so every step is a movement step and the steps/sec-vs-N curve reflects parallel
scaling rather than battle-length noise.
"""
# BLAS thread caps MUST be set before numpy is imported anywhere, or the
# per-process pools are already sized and N workers oversubscribe the cores.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tesserack.config import ExperimentConfig
from tesserack.vectorized import VectorizedTrainer


def parse_workers(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "train"])
    ap.add_argument("config")
    ap.add_argument("--workers", default="1,2,4,8")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--k", type=int, default=16, help="experience chunk size per worker push")
    ap.add_argument("--hang-timeout", type=float, default=60.0,
                    help="seconds of worker silence before the watchdog restarts it")
    ap.add_argument("--broadcast", type=float, default=2.0,
                    help="seconds between weight broadcasts to workers (lower = fresher acting policy)")
    ap.add_argument("--value-baseline", action="store_true",
                    help="lever 2: train an advantage actor-critic (learned V(s) baseline)")
    ap.add_argument("--n-step", type=int, default=None,
                    help="lever 2: credit each action with the discounted n-step return (default: config value)")
    ap.add_argument("--collision-grid", action="store_true",
                    help="phase 3: feed a local walkability patch into the state vector")
    ap.add_argument("--visited-grid", action="store_true",
                    help="phase 3 memory: feed a local visited patch into the state vector")
    ap.add_argument("--novelty", type=float, default=None,
                    help="phase 3 memory: reward for stepping onto a new tile (e.g. 0.1)")
    ap.add_argument("--goal-bearing", action="store_true",
                    help="phase 3: feed a bearing toward the next objective's map")
    ap.add_argument("--state-dim", type=int, default=None,
                    help="override policy state_dim (128 needed for the memory patch)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="policy .npz path (train mode)")
    args = ap.parse_args()

    base_cfg = ExperimentConfig.from_file(args.config)
    if args.value_baseline:
        base_cfg.policy.use_value_baseline = True
    if args.n_step is not None:
        base_cfg.policy.n_step = args.n_step
    if args.collision_grid:
        base_cfg.policy.use_collision_grid = True
    if args.visited_grid:
        base_cfg.policy.use_visited_grid = True
    if args.goal_bearing:
        base_cfg.policy.use_goal_bearing = True
    if args.novelty is not None:
        base_cfg.novelty_reward = args.novelty
    if args.state_dim is not None:
        base_cfg.policy.state_dim = args.state_dim
    scratch = os.environ.get("TESSERACK_SCRATCH", "/tmp/tesserack_vec")

    if args.mode == "bench":
        workers = parse_workers(args.workers)
        print(f"Throughput scaling on {args.config}")
        print(f"  state: {base_cfg.emulator.save_state_path}")
        print(f"  cadence: hold={base_cfg.emulator.action_hold_frames} "
              f"rel={base_cfg.emulator.action_release_frames} "
              f"skip={base_cfg.emulator.frame_skip}  |  K={args.k}  "
              f"~{args.seconds}s/point\n")
        print(f"  {'N':>3}  {'steps/sec':>10}  {'per-worker':>11}  {'speedup':>8}  {'efficiency':>10}")
        base = None
        for n in workers:
            cfg = ExperimentConfig.from_file(args.config)
            trainer = VectorizedTrainer(cfg, num_workers=n, chunk=args.k,
                                        hang_timeout=args.hang_timeout,
                                        base_seed=args.seed, scratch_dir=scratch)
            total, dt, sps = trainer.benchmark(seconds=args.seconds)
            if base is None:
                base = sps
            speedup = sps / base
            eff = speedup / n * 100.0
            print(f"  {n:>3}  {sps:>10.1f}  {sps/n:>11.1f}  {speedup:>7.2f}x  {eff:>9.0f}%")
        print("\n(per-worker = steps/sec / N; efficiency = speedup / N)")

    else:  # train
        n = parse_workers(args.workers)[0]
        cfg = base_cfg
        print(f"Vectorized training: {n} workers, chunk={args.k}, "
              f"broadcast={args.broadcast}s, target {args.steps} steps")
        trainer = VectorizedTrainer(cfg, num_workers=n, chunk=args.k,
                                    hang_timeout=args.hang_timeout,
                                    broadcast_every=args.broadcast,
                                    base_seed=args.seed, scratch_dir=scratch)
        total, dt = trainer.train(max_steps=args.steps)
        print(f"\nDone: {total} steps in {dt/60:.1f} min = {total/dt:.1f} steps/sec")
        print(f"  maps visited: {len(trainer.maps_visited)}  "
              f"checkpoints: {sorted(trainer.checkpoints)}")
        out = args.out or f"runs/vec_{n}w_policy.npz"
        trainer.save_policy(out)
        print(f"  saved policy: {out}")
        # Hard-exit once the policy is on disk. A plain return intermittently
        # hangs at interpreter teardown: multiprocessing's atexit handler tries
        # to join worker processes and queue feeder threads, and if a worker is
        # wedged in native mGBA (ignoring SIGTERM) or a cmd_q feeder is mid-flush
        # to a stopped worker, that join blocks FOREVER at 0% CPU - the run's
        # work is fully done and saved, but the container never exits (observed
        # ~2h). os._exit skips all of that; the OS reaps the children. Only the
        # train path does this; bench is short-lived and returns normally.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
