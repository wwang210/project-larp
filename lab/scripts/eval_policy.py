"""Does training actually improve the policy?

Every earlier measurement compared a run's last quarter to its first, which
cannot separate "the policy got better" from "the agent wandered somewhere
richer". This evaluates trained vs untrained weights on the SAME fixed start
state, with training and exploration both switched off, so the only variable
is what the weights learned.

Paired by evaluation seed: each pair sees identical sampling noise.

    python eval_policy.py <trained.npz> [steps] [pairs]
"""
import sys, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from tesserack.config import ExperimentConfig
from tesserack.harness import Harness
from tesserack.unit_tests import UnitTestRewarder

WEIGHTS = sys.argv[1]
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2500
PAIRS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
BASE_SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1000


def evaluate(weights, eval_seed, steps):
    cfg = ExperimentConfig.from_file(str(Path(__file__).resolve().parent.parent / "configs" / "ab" / "d_n1_s42.json"))
    cfg.max_steps = steps
    cfg.save_checkpoints = False
    cfg.seed = eval_seed
    # No exploration and no learning: measure the weights as they stand.
    cfg.policy.epsilon_start = 0.0
    cfg.policy.epsilon_end = 0.0
    cfg.policy.load_weights = weights
    # Catching is disabled during evaluation. It measures the policy's
    # navigation, and attempt_catch adds enormous per-step cost (6 full-primed
    # attempts) plus capture-RNG variance that has nothing to do with what the
    # weights learned. A trained policy that walks into grass every step at
    # eps=0 otherwise made a single 250-step window take ~8 minutes. Wild
    # battles are still fled, so both arms see identical conditions and the
    # paired delta stays valid.
    cfg.catch_when_rewarded = False

    h = Harness(cfg)
    h.epsilon = 0.0

    total = {"r": 0.0, "t1": 0.0, "t3": 0.0}
    orig = UnitTestRewarder.reward

    def counting(self, prev, curr):
        r, b, f = orig(self, prev, curr)
        total["r"] += r
        total["t1"] += b.tier1
        total["t3"] += b.tier3
        return r, b, f

    UnitTestRewarder.reward = counting
    try:
        prev = h.state_reader.read()
        moves = 0
        maps = set()
        for _ in range(steps):
            h._execute_pure_rl_step(prev)   # no train_step, no epsilon decay
            curr = h.state_reader.read()
            if (curr.player_x, curr.player_y) != (prev.player_x, prev.player_y):
                moves += 1
            maps.add(curr.map_name)
            prev = curr
    finally:
        UnitTestRewarder.reward = orig
    return total["r"], moves, len(maps)


print(f"weights: {WEIGHTS}")
print(f"{'seed':>5}{'untrained':>12}{'trained':>10}{'delta':>10}"
      f"{'mv un':>8}{'mv tr':>8}{'maps un':>9}{'maps tr':>9}")
deltas = []
for i in range(PAIRS):
    seed = BASE_SEED + i
    u_r, u_mv, u_mp = evaluate(None, seed, STEPS)
    t_r, t_mv, t_mp = evaluate(WEIGHTS, seed, STEPS)
    deltas.append(t_r - u_r)
    print(f"{seed:>5}{u_r:>12.1f}{t_r:>10.1f}{t_r - u_r:>+10.1f}"
          f"{u_mv:>8}{t_mv:>8}{u_mp:>9}{t_mp:>9}")

import statistics as st, math
m = st.mean(deltas)
s = st.stdev(deltas) if len(deltas) > 1 else 0.0
t = m / (s / math.sqrt(len(deltas))) if s else float("nan")
print(f"\npaired delta (trained - untrained): mean {m:+.1f}  sd {s:.1f}  "
      f"t={t:.2f}  df={len(deltas)-1}  positive {sum(1 for d in deltas if d > 0)}/{len(deltas)}")
