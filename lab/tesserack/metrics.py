"""Metrics logging and experiment tracking."""

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional
from .progress import ProgressTracker


@dataclass
class TaskMetrics:
    task_type: str
    target: str
    success: bool
    steps: int
    llm_calls: int
    failure_reason: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class CheckpointMetrics:
    checkpoint_id: int
    name: str
    tasks_attempted: int
    tasks_succeeded: int
    total_steps: int
    total_llm_calls: int
    deaths: int
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class RewardWindow:
    """Aggregated reward over a block of steps.

    Per-step rows would be tens of thousands of lines for a real run and are
    mostly noise; a rolling window is what a learning curve is actually read
    from.
    """
    step: int
    reward_sum: float
    reward_mean: float
    tier1: float
    tier2: float
    tier3: float
    penalties: float
    moves: int
    distinct_maps: int
    tests_fired: int
    train_loss: Optional[float] = None
    epsilon: Optional[float] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class RunMetrics:
    run_id: str
    config_hash: str
    started_at: str
    ended_at: Optional[str] = None
    # Count of DISTINCT checkpoints credited, not the highest id reached.
    # These differ whenever the start save satisfies checkpoints out of order,
    # which the shipped mid-game state does: it grants 1, 3, 4 and 7 at step 0,
    # so a highest-id reading of 7 overstated progress nearly two-fold.
    checkpoints_reached: int = 0
    checkpoint_ids: list = field(default_factory=list)
    total_steps: int = 0
    total_llm_calls: int = 0
    total_deaths: int = 0
    final_badges: int = 0
    final_party: list = field(default_factory=list)
    success: bool = False
    progress: dict = field(default_factory=dict)
    # Reward totals for the whole run, so a summary alone says whether the
    # agent was being rewarded or punished on balance.
    total_reward: float = 0.0
    tier1_total: float = 0.0
    tier2_total: float = 0.0
    tier3_total: float = 0.0
    penalty_total: float = 0.0
    maps_visited: list = field(default_factory=list)
    reward_first_quarter: float = 0.0
    reward_last_quarter: float = 0.0


class MetricsLogger:
    """Logs metrics for experiment tracking."""

    def __init__(self, run_dir: Path, config: dict):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.config = config
        self.config_hash = self._hash_config(config)

        # Initialize run metrics
        self.run_metrics = RunMetrics(
            run_id=self.run_id,
            config_hash=self.config_hash,
            started_at=datetime.now().isoformat(),
        )

        # Task and checkpoint logs
        self.task_log: list[TaskMetrics] = []
        self.checkpoint_log: list[CheckpointMetrics] = []
        self.progress = ProgressTracker(self._append_to_log)

        # Reward accumulation for the current window
        self.reward_window_size = 250
        self.reward_log: list[RewardWindow] = []
        self._w = self._new_window()
        self._all_maps: set[str] = set()
        self._window_rewards: list[float] = []

        # Save config
        self._save_config()

    def _hash_config(self, config: dict) -> str:
        """Create hash of config for comparison."""
        import hashlib
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]

    def _save_config(self):
        """Save config to run directory."""
        config_path = self.run_dir / f"{self.run_id}_config.json"
        with open(config_path, "w") as f:
            json.dump(self.config, f, indent=2)

    def log_task(
        self,
        task_type: str,
        target: str,
        success: bool,
        steps: int,
        llm_calls: int = 1,
        failure_reason: str = "",
    ):
        """Log a task attempt."""
        metrics = TaskMetrics(
            task_type=task_type,
            target=target,
            success=success,
            steps=steps,
            llm_calls=llm_calls,
            failure_reason=failure_reason,
        )
        self.task_log.append(metrics)

        # Update run totals
        self.run_metrics.total_steps += steps
        self.run_metrics.total_llm_calls += llm_calls

        # Append to task log file
        self._append_to_log("tasks", asdict(metrics))

    def log_checkpoint(
        self,
        checkpoint_id: int,
        name: str,
        tasks_attempted: int,
        tasks_succeeded: int,
        total_steps: int,
        total_llm_calls: int,
        deaths: int,
    ):
        """Log checkpoint completion."""
        metrics = CheckpointMetrics(
            checkpoint_id=checkpoint_id,
            name=name,
            tasks_attempted=tasks_attempted,
            tasks_succeeded=tasks_succeeded,
            total_steps=total_steps,
            total_llm_calls=total_llm_calls,
            deaths=deaths,
        )
        self.checkpoint_log.append(metrics)
        if checkpoint_id not in self.run_metrics.checkpoint_ids:
            self.run_metrics.checkpoint_ids.append(checkpoint_id)
        self.run_metrics.checkpoints_reached = len(self.run_metrics.checkpoint_ids)
        self.run_metrics.total_deaths += deaths

        self._append_to_log("checkpoints", asdict(metrics))

    def log_death(self):
        """Log a death/whiteout."""
        self.run_metrics.total_deaths += 1

    # ---------- reward / learning curve ----------

    def _new_window(self) -> dict:
        return {"reward": 0.0, "tier1": 0.0, "tier2": 0.0, "tier3": 0.0,
                "penalties": 0.0, "moves": 0, "maps": set(), "fired": 0,
                "n": 0, "loss": None, "epsilon": None}

    def log_step_reward(self, step: int, reward: float, breakdown, fired,
                        moved: bool, map_name: str,
                        loss: Optional[float] = None,
                        epsilon: Optional[float] = None):
        """Accumulate one step; flushes a window every reward_window_size steps."""
        w = self._w
        w["n"] += 1
        w["reward"] += reward
        if breakdown is not None:
            w["tier1"] += breakdown.tier1
            w["tier2"] += breakdown.tier2
            w["tier3"] += breakdown.tier3
            w["penalties"] += breakdown.penalties
        w["fired"] += len(fired or ())
        if moved:
            w["moves"] += 1
        if map_name:
            w["maps"].add(map_name)
            self._all_maps.add(map_name)
        if loss is not None:
            w["loss"] = loss
        if epsilon is not None:
            w["epsilon"] = epsilon

        self.run_metrics.total_reward += reward
        if breakdown is not None:
            self.run_metrics.tier1_total += breakdown.tier1
            self.run_metrics.tier2_total += breakdown.tier2
            self.run_metrics.tier3_total += breakdown.tier3
            self.run_metrics.penalty_total += breakdown.penalties

        if w["n"] >= self.reward_window_size:
            self.flush_reward_window(step)

    def flush_reward_window(self, step: int):
        w = self._w
        if not w["n"]:
            return
        entry = RewardWindow(
            step=step,
            reward_sum=round(w["reward"], 4),
            reward_mean=round(w["reward"] / w["n"], 5),
            tier1=round(w["tier1"], 4),
            tier2=round(w["tier2"], 4),
            tier3=round(w["tier3"], 4),
            penalties=round(w["penalties"], 4),
            moves=w["moves"],
            distinct_maps=len(w["maps"]),
            tests_fired=w["fired"],
            train_loss=w["loss"],
            epsilon=round(w["epsilon"], 4) if w["epsilon"] is not None else None,
        )
        self.reward_log.append(entry)
        self._window_rewards.append(entry.reward_mean)
        self._append_to_log("rewards", asdict(entry))
        self._w = self._new_window()

    def finalize(
        self,
        success: bool,
        final_badges: int,
        final_party: list,
    ):
        """Finalize run and save summary."""
        self.flush_reward_window(self.run_metrics.total_steps)
        self.run_metrics.ended_at = datetime.now().isoformat()
        self.run_metrics.success = success
        self.run_metrics.final_badges = final_badges
        self.run_metrics.final_party = final_party
        self.run_metrics.progress = self.progress.summary()
        self.run_metrics.maps_visited = sorted(self._all_maps)

        # First vs last quarter of the windowed means: the cheapest read on
        # whether reward trended anywhere over the run.
        wins = self._window_rewards
        # Two windows is enough to say something; requiring four made short
        # runs report 0.0000 -> 0.0000, which reads as "flat" rather than
        # "not enough data".
        if len(wins) >= 2:
            q = max(1, len(wins) // 4)
            self.run_metrics.reward_first_quarter = round(sum(wins[:q]) / q, 5)
            self.run_metrics.reward_last_quarter = round(sum(wins[-q:]) / q, 5)

        # Save run summary
        summary_path = self.run_dir / f"{self.run_id}_summary.json"
        with open(summary_path, "w") as f:
            json.dump(asdict(self.run_metrics), f, indent=2)

        print(f"\nRun complete: {self.run_id}")
        print(f"  Checkpoints: {self.run_metrics.checkpoints_reached} "
              f"{sorted(self.run_metrics.checkpoint_ids)}")
        print(f"  Steps: {self.run_metrics.total_steps}")
        current = self.run_metrics.progress.get('current')
        if current:
            print(f"  Current location: {current['location']}")
            print(f"  Confirmed badges: {current['badge_count']} "
                  f"(gained bitmask: {self.run_metrics.progress['badges_gained']})")
            print(f"  Next gym readiness: {current['gym_readiness']}")
        print(f"  LLM calls: {self.run_metrics.total_llm_calls}")
        print(f"  Deaths: {self.run_metrics.total_deaths}")
        print(f"  Total reward: {self.run_metrics.total_reward:.2f} "
              f"(t1 {self.run_metrics.tier1_total:.2f} / "
              f"t2 {self.run_metrics.tier2_total:.2f} / "
              f"t3 {self.run_metrics.tier3_total:.2f} / "
              f"pen {self.run_metrics.penalty_total:.2f})")
        print(f"  Reward/step: first quarter {self.run_metrics.reward_first_quarter:.4f} "
              f"-> last quarter {self.run_metrics.reward_last_quarter:.4f}")
        print(f"  Maps visited: {len(self.run_metrics.maps_visited)}")
        print(f"  Success: {success}")

    def _append_to_log(self, log_name: str, data: dict):
        """Append entry to JSONL log file."""
        log_path = self.run_dir / f"{self.run_id}_{log_name}.jsonl"
        with open(log_path, "a") as f:
            f.write(json.dumps(data) + "\n")

    def get_task_stats(self) -> dict:
        """Get summary statistics for tasks."""
        if not self.task_log:
            return {}

        total = len(self.task_log)
        successes = sum(1 for t in self.task_log if t.success)

        by_type = {}
        for t in self.task_log:
            if t.task_type not in by_type:
                by_type[t.task_type] = {"total": 0, "success": 0, "steps": 0}
            by_type[t.task_type]["total"] += 1
            by_type[t.task_type]["success"] += 1 if t.success else 0
            by_type[t.task_type]["steps"] += t.steps

        return {
            "total_tasks": total,
            "success_rate": successes / total if total > 0 else 0,
            "by_type": by_type,
        }
