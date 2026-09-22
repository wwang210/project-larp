"""Main harness orchestrating the LLM + Policy Network loop."""

from pathlib import Path
import os
from typing import Optional
import time
import random
import numpy as np

from collections import deque

from .emulator import Emulator
from .state import StateReader, GameState, MAP_NAMES, Addresses
from .tasks import Task, TaskType, TaskStatus, TaskChecker, parse_task
from .bundles import normalize
from .frontier import FrontierPlanner
from . import battle
from .llm import Planner, OllamaBackend, OpenAIBackend, LlamaCppBackend, LLMConfig, GUIDE
from .policy import PolicyNetwork, Experience, ACTION_TO_IDX
from .metrics import MetricsLogger
from .config import ExperimentConfig, CHECKPOINTS
from .server import LabServerSync
from .unit_tests import UnitTestRewarder


class Harness:
    """Main experiment harness."""

    # Consecutive navigate steps with in_battle set and NO LIVE ENEMY before
    # the flag is treated as stale. See the watchdog in _navigate_step.
    #
    # Not zero, because "in battle with every enemy at 0 HP" is also the
    # legitimate battle-END sequence, which clears on its own within a few
    # steps - measured resolving in 4. 30 is comfortably past that while
    # recovering ~94% of the 515-step stall that motivated this.
    BATTLE_STALL_LIMIT = 30
    # While the stale latch is held but an enemy is alive, re-test it
    # by fighting for one step this often - see _battle_watchdog.
    STALE_RECHECK_INTERVAL = 60

    # How many consecutive LLM-issued navigate tasks may target a map
    # already visited this run before _get_next_task overrides the next
    # one with a direct forward target. See that method's own comment for
    # the live failure this guards against and why it is a streak, not a
    # blanket "no backward targets ever" rule.
    BACKWARD_STREAK_LIMIT = 2

    # Steps held back when sizing a task, so a task that fails still leaves
    # the replan room to act. A FIXED reserve, deliberately not a share of
    # what remains - see _budget_within_run for what the proportional version
    # did. MIN_NAVIGATE_BUDGET floors the result so the tail of a run cannot
    # churn out near-zero-budget tasks.
    REPLAN_RESERVE = 250
    MIN_NAVIGATE_BUDGET = 150

    # Consecutive trainer-battle turns with NOTHING changing on either side
    # before _handle_trainer_battle treats it as a missed forced switch. Small
    # enough to recover fast (the measured freeze burned 300+ steps), large
    # enough that an ordinary turn - which always changes some HP, or ends the
    # battle - can never reach it.
    FORCED_SWITCH_STALL_LIMIT = 4

    def __init__(self, config: ExperimentConfig, enable_server: bool = False):
        self.config = config
        self.total_steps = 0
        self.current_checkpoint = 0
        self.enable_server = enable_server

        # Initialize seeds for reproducibility
        self._init_seeds()

        # Initialize components
        self._init_emulator()

        # In pure_rl mode, LLM is not part of the runtime loop
        if self.config.agent_mode == "hierarchical_llm":
            self._init_llm()
        else:
            self.planner = None

        self._init_policy()
        self._init_metrics()
        self._init_rewarder()

        if enable_server:
            self._init_server()
        else:
            self.server = None

        # Task management
        self.task_checker = TaskChecker()
        # Maps seen this run, for checkpoints whose condition is "reach X".
        self._visited_maps: set[str] = set()
        # Checkpoint ids already credited. See _check_checkpoint for why this
        # is a set rather than a high-water mark.
        self._reached_checkpoints: set[int] = set()
        # Feature-based memory: the set of (bank, num, x, y) tiles stepped on
        # this run, and whether any memory machinery is active at all (so the
        # off path stays exactly as before). Each worker/run keeps its own.
        self._visited: set[tuple] = set()
        self._use_memory = (
            getattr(self.config.policy, "use_visited_grid", False)
            or getattr(self.config, "novelty_reward", 0.0) > 0
        )
        # Goal-bearing: a map-connectivity graph accumulated as the agent visits
        # maps ((bank,num) -> {direction: (bank,num)}), and a reverse map-name
        # lookup so a checkpoint's target name resolves to a (bank,num).
        self._use_bearing = getattr(self.config.policy, "use_goal_bearing", False)
        self._conn_graph: dict = {}
        self._name_to_map = {name: bn for bn, name in MAP_NAMES.items()}
        # Maps (bank,num) the agent has stood on this run - used to pick the
        # bearing target, since workers do not run _check_checkpoint.
        self._maps_seen: set = set()
        # Progression reward: pay once per new FURTHEST progression map. Maps are
        # ordered by their CHECKPOINTS index; the furthest reached is a high-
        # water mark seeded lazily from the START map (None until the first
        # env_step) so the starting map never scores as progress. A fresh
        # Harness per run/worker resets it - there is no shared episode reset.
        self._progression_reward = getattr(self.config, "progression_reward", 0.0)
        self._progress_map_idx = {
            self._name_to_map[cp["map_visited"]]: i
            for i, cp in enumerate(CHECKPOINTS)
            if cp.get("map_visited") in self._name_to_map
        }
        self._max_progress_idx: Optional[int] = None
        # Most recent training loss, attached to the reward window so the
        # learning curve and the loss curve line up on the same axis.
        self._last_loss: float | None = None
        self.current_task: Optional[Task] = None
        self.replan_count = 0
        # How many times IN A ROW the exact same navigate target has just
        # failed - see _get_next_task's budget escalation. A fresh boot
        # (or any different target) starts this at 0.
        self._same_target_fail_streak = 0
        # How many times IN A ROW the LLM has asked to navigate to a map
        # already visited this run - see _get_next_task's backward-streak
        # guard. A fresh boot (or any genuinely new-map target) starts
        # this at 0.
        self._backward_streak = 0
        # Guide bridge: NAVIGATE tasks (hierarchical_llm) are driven by the
        # FrontierPlanner rather than the RL policy - measured this session, the
        # trained policy does not reliably navigate even to reward-adjacent
        # targets, while RAM-grounded BFS does. Lazy singleton so it keeps its
        # learned map graph / blocked-tile knowledge across tasks in one run.
        # See _navigate_step.
        self._nav_planner: Optional[FrontierPlanner] = None
        self._nav_stuck_steps = 0
        # Stale-in_battle watchdog state - see _navigate_step.
        self._battle_stall = 0
        self._battle_stale = False
        self._battle_stale_steps = 0
        # Forced-switch watchdog state - see _handle_trainer_battle. A
        # signature of both sides' HP, and how many turns it has been
        # identical.
        self._battle_sig = None
        self._battle_no_progress = 0
        # Whether the forced-switch watchdog has already fired in the CURRENT
        # battle - see _handle_trainer_battle. Reset when the battle ends.
        self._fs_fired_this_battle = False
        # Previous (party HP, enemy HP, player x/y) seen by _battle_watchdog,
        # so it can detect a battle in which literally nothing moves - see the
        # comment there.
        self._battle_sig_wd = None

    def _init_seeds(self):
        """Initialize random seeds for reproducibility."""
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)

    @property
    def _excluded_actions(self) -> set:
        """Actions masked out of policy selection.

        START opens the pause menu and SELECT the registered-item slot; both
        block movement until dismissed, and neither advances any objective in
        the pure-RL navigation task. Leaving them in produced stuck streaks of
        70+ steps in measurement.
        """
        if getattr(self.config.policy, "exclude_menu_actions", True):
            return {"start", "select"}
        return set()

    def _init_rewarder(self):
        """Initialize unit test rewarder."""
        self.unit_rewarder = UnitTestRewarder(self.config.unit_tests)

    def _dummy_task(self) -> Optional[Task]:
        """Get dummy task for pure RL mode."""
        if self.config.policy.ignore_task:
            return None
        # Constant task vector for compatibility
        return Task(type=TaskType.NAVIGATE, target="(pure_rl)", status=TaskStatus.ACTIVE)

    def _init_emulator(self):
        """Initialize emulator and state reader."""
        self.emulator = Emulator(
            rom_path=self.config.emulator.rom_path,
            headless=self.config.emulator.headless,
            speed=self.config.emulator.speed,
        )
        self.state_reader = StateReader(self.emulator)

        # Three ways to start, checked in priority order:
        # 1. continue_from_save: title screen -> CONTINUE, loading the real
        #    .sav next to the ROM (autoload_save() already read it on
        #    construction) - for a save produced by playing manually. Takes
        #    priority over save_state_path since it implies that's the
        #    actually-intended state.
        # 2. save_state_path: a raw core-state dump (Emulator.save_state),
        #    e.g. one of this project's own generated checkpoints.
        # 3. neither: boot a brand new game through the full intro.
        if self.config.emulator.continue_from_save:
            self.emulator.continue_from_title(state_reader=self.state_reader)
        elif self.config.emulator.save_state_path:
            self.emulator.load_state(self.config.emulator.save_state_path)
            # Warm up a few frames for stable RAM reads
            self.emulator.step(60)
        else:
            # Boot through title screen and intro
            self.emulator.boot_to_game(state_reader=self.state_reader)

    def _init_llm(self):
        """Initialize LLM backend and planner."""
        # The experiment seed drives the LLM's sampling too, unless the config
        # pins one explicitly. Without this the seed reached Python and numpy
        # but NOT the model, so two runs of the "same" seed diverged and no
        # prompt/guide A/B was readable - see LLMConfig.seed.
        llm_seed = getattr(self.config.llm, "seed", None)
        if llm_seed is None:
            llm_seed = self.config.seed
        llm_config = LLMConfig(
            model=self.config.llm.model,
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
            base_url=self.config.llm.base_url,
            timeout=getattr(self.config.llm, "timeout", 300.0),
            seed=llm_seed,
        )

        if self.config.llm.backend == "ollama":
            backend = OllamaBackend(llm_config)
        elif self.config.llm.backend == "openai":
            backend = OpenAIBackend(llm_config, self.config.llm.api_key)
        elif self.config.llm.backend == "llamacpp":
            backend = LlamaCppBackend(llm_config, self.config.llm.model_path)
            # Optionally start server if not running
            if self.config.llm.model_path:
                backend.start_server()
        else:
            raise ValueError(f"Unknown LLM backend: {self.config.llm.backend}")

        self.planner = Planner(backend)

    def _init_policy(self):
        """Initialize policy network."""
        self.policy = PolicyNetwork(
            state_dim=self.config.policy.state_dim,
            task_dim=self.config.policy.task_dim,
            hidden_dim=self.config.policy.hidden_dim,
            learning_rate=self.config.policy.learning_rate,
            normalize_advantage=self.config.policy.normalize_advantage,
            gamma=self.config.policy.gamma,
            n_step=self.config.policy.n_step,
            use_value_baseline=getattr(self.config.policy, "use_value_baseline", False),
            value_coef=getattr(self.config.policy, "value_coef", 0.5),
            use_collision_grid=getattr(self.config.policy, "use_collision_grid", False),
            use_visited_grid=getattr(self.config.policy, "use_visited_grid", False),
            use_goal_bearing=getattr(self.config.policy, "use_goal_bearing", False),
        )

        if self.config.policy.load_weights:
            self.policy.load(self.config.policy.load_weights)

        self.epsilon = self.config.policy.epsilon_start

    def _init_metrics(self):
        """Initialize metrics logger."""
        runs_dir = Path(self.config.runs_dir)
        self.metrics = MetricsLogger(runs_dir, self.config.to_dict())

    def _init_server(self):
        """Initialize WebSocket server for browser UI."""
        # Bind on all interfaces by default. The lab normally runs inside a
        # container, where the previous "localhost" default bound to the
        # container's loopback - Docker's published port then had nothing to
        # forward to, so the browser saw a TCP accept from the proxy followed
        # by a failed WebSocket handshake. Override with TESSERACK_WS_HOST.
        host = os.environ.get("TESSERACK_WS_HOST", "0.0.0.0")
        port = int(os.environ.get("TESSERACK_WS_PORT", "8765"))
        self.server = LabServerSync(host=host, port=port)
        self.server.start()
        self.server.update_status(
            experiment_name=self.config.name,
            is_running=True,
        )
        print(f"WebSocket server listening on {host}:{port} (connect via ws://localhost:{port})")

    def run(self) -> bool:
        """Run the main loop until target or max steps reached."""
        print(f"Starting experiment: {self.config.name}")
        print(f"Mode: {self.config.agent_mode}, Reward: {self.config.reward_mode}")
        print(f"Target: Checkpoint {self.config.target_checkpoint or 'max'}")
        print(f"Max steps: {self.config.max_steps}")
        # Surface reward coverage before the run, not after. A 100k-step run
        # once scored Tier 3 = 0.00 because only 1 of 44 Tier 3 tests was ever
        # in scope; that is a two-second check.
        try:
            print(self.unit_rewarder.audit(self.state_reader.read().map_name))
        except Exception:
            pass
        print()

        try:
            watch_fps = getattr(self.config, "watch_fps", 0)
            # Watch mode: stream frames DURING each action (the walking
            # animation), paced to real time, via an emulator frame hook.
            # Sending only one frame per completed action is what made the
            # browser teleport a tile at a time no matter the rate.
            if self.server and watch_fps > 0:
                self._install_watch_hook(watch_fps)

            while self.total_steps < self.config.max_steps:
                # Check pause/speed from server
                if self.server:
                    while self.server.should_pause():
                        time.sleep(0.1)

                # Check if we've reached target
                if self._check_target_reached():
                    self._finalize(success=True)
                    return True

                # Get current state
                state = self.state_reader.read()
                self._observe_progress(state)

                # Without watch mode, keep the historical every-6th-step frame
                # throttle for an uncapped run. In watch mode the frame hook
                # streams frames and state, so skip this.
                if self.server and watch_fps == 0 and self.total_steps % 6 == 0:
                    frame_data = self.emulator.get_screen_png()
                    if frame_data:
                        self.server.send_frame(frame_data)
                    self.server.send_state(state.to_dict())

                # Check for death/whiteout (simplified: check if in Pallet with no badges expected)
                if self._check_death(state):
                    self.metrics.log_death()
                    print("  [DEATH] Whited out!")

                # Checkpoint progress is a property of the game state, not of
                # the agent architecture. This used to live only inside
                # _execute_task, so pure_rl runs never evaluated checkpoints
                # at all and always reported zero.
                self._check_checkpoint(state)

                # Execute based on mode
                if self.config.agent_mode == "pure_rl":
                    # Pure RL: policy selects actions every step
                    self._observe_progress(state)
                    self._execute_pure_rl_step(state)
                else:
                    # Hierarchical mode (existing behavior)
                    if self.current_task is None or self.current_task.status != TaskStatus.ACTIVE:
                        self._get_next_task(state)

                    if self.current_task:
                        self._observe_progress(state)
                        self._execute_task_step(state)

                # Periodic training. train_step returns None when it has not
                # trained (buffer too small) and otherwise the loss, which is
                # routinely NEGATIVE. The old `loss > 0` gate treated every
                # negative-loss step as "no training", so [TRAIN] logged only
                # intermittently and _last_loss - which the metrics curve reads
                # - froze stale at the last positive value.
                if self.total_steps % self.config.policy.train_every == 0:
                    loss = self.policy.train_step(self.config.policy.batch_size)
                    if loss is not None:
                        self._last_loss = loss
                        print(f"  [TRAIN] Loss: {loss:.4f}")

                # Periodic metrics broadcast
                if self.server and self.total_steps % 10 == 0:
                    self.server.send_metrics({
                        "total_steps": self.total_steps,
                        "epsilon": self.epsilon,
                        "checkpoint": self.current_checkpoint,
                        "progress": self.metrics.progress.current,
                    })

                # Decay epsilon
                self.epsilon = max(
                    self.config.policy.epsilon_end,
                    self.epsilon * self.config.policy.epsilon_decay,
                )
                # Pacing now happens inside the frame hook (real time), not
                # per step, so there is nothing to sleep here.

            # Max steps reached
            self._finalize(success=False)
            return False

        except KeyboardInterrupt:
            print("\nInterrupted by user")
            self._finalize(success=False)
            return False

        finally:
            self.emulator.close()

    def _install_watch_hook(self, watch_fps: int):
        """Stream mid-action frames to the browser at ~real time.

        watch_fps is the target BROWSER frame rate. The emulator runs at ~60
        fps native, so the hook fires every round(60 / watch_fps) frames and
        sleeps to keep each emission real-time paced - the game plays at 1x,
        smoothly, instead of teleporting one tile per completed action.

        State (party, position, badges) is sent far less often than the frame
        - it changes slowly and is not worth encoding 30x a second.
        """
        interval = max(1, round(60 / watch_fps))
        self.emulator.frame_hook_interval = interval
        # Real-time budget per emission, scaled by the speed multiplier
        # (1.5 -> each emission is allowed 1/1.5 as long -> 1.5x playback).
        speed = max(0.1, getattr(self.config, "watch_speed", 1.0))
        target_dt = interval / 60.0 / speed
        self._watch_last = time.time()
        self._watch_state_ctr = 0

        def stream():
            png = self.emulator.get_screen_png()
            if png:
                self.server.send_frame(png)
            self._watch_state_ctr += 1
            if self._watch_state_ctr % 8 == 0:
                self.server.send_state(self.state_reader.read().to_dict())
            # Pace to real time: hold each emission to its frame budget.
            remaining = target_dt - (time.time() - self._watch_last)
            if remaining > 0:
                time.sleep(remaining)
            self._watch_last = time.time()

        self.emulator.frame_hook = stream

    def _get_next_task(self, state: GameState):
        """Query LLM for next task."""
        objective = self._get_current_objective()
        needs_bill = (state.has_cascade_badge and not (state.badges & 4)
                      and state.story_flags.get('ss_ticket') is False)
        needs_captain = (state.has_cascade_badge and not (state.badges & 4)
                         and state.story_flags.get('ss_ticket') is True
                         and state.story_flags.get('hm_cut') is False
                         and ('VERMILION CITY' in self._visited_maps or state.map_name.startswith('SSANNE')))
        needs_rocket = (state.has_cascade_badge and not (state.badges & 4)
                        and state.story_flags.get('ss_ticket') is True
                        and state.story_flags.get('recovered_dig') is False)
        needs_nurse = (state.has_cascade_badge and not (state.badges & 4)
                       and any(p.current_hp == 0 for p in state.party))
        if needs_bill:
            objective = 'Help Bill in Route 25 Sea Cottage and obtain the S.S. Ticket to open Cerulean exits'
        elif state.has_cascade_badge and not (state.badges & 4):
            objective = ('Defeat Lt. Surge (Thunder Badge)' if 'VERMILION CITY' in self._visited_maps
                         else 'Reach Vermilion City')
        if needs_captain:
            objective = 'Obtain HM01 Cut from the S.S. Anne Captain before entering Vermilion Gym'
        if needs_rocket:
            objective = 'Go through Cerulean City House 2 and defeat the Rocket behind it to open the southbound path'
        if needs_nurse:
            objective = 'Heal the fainted party at the Pokemon Center before continuing'
        failure_context = None
        failed_target_map = None

        if self.current_task and self.current_task.status == TaskStatus.FAILED:
            failure_context = f"Previous task '{self.current_task.to_prompt()}' failed after {self.current_task.steps_taken} steps"
            if self.current_task.type == TaskType.NAVIGATE and self._nav_planner is not None:
                failed_target_map = self._resolve_task_map(self.current_task)

        print(f"\n[LLM] Requesting task for: {objective}")

        # Notify clients of LLM request
        if self.server:
            prompt_preview = f"State: {state.location}, Party: {len(state.party)} Pokemon"
            self.server.send_llm_request(prompt_preview, objective)

        # What the frontier planner has already confirmed this run (or loaded
        # from a prior one - see save_cache/load_cache) about how maps
        # connect, so the LLM has SOME visibility into what's already been
        # explored instead of none. None on the very first task, before any
        # navigate task has created self._nav_planner.
        map_knowledge = self._nav_planner.graph_digest() if self._nav_planner else None

        response = self.planner.get_next_task(state, objective, failure_context, map_knowledge)
        print(f"[LLM] Response: {response[:100]}...")

        task = parse_task(response)
        if needs_nurse:
            task = Task(TaskType.TALK, 'Nurse', 'Recover the party before continuing')
        elif needs_bill:
            # A verified prerequisite, not an inferred visit or checkpoint credit.
            task = Task(TaskType.TALK, 'Bill', 'Obtain the S.S. Ticket before leaving Cerulean')
        elif needs_rocket:
            task = Task(TaskType.TALK, 'Cerulean Rocket', 'Open the southbound path through the robbed house')
        elif needs_captain:
            task = Task(TaskType.TALK, 'SS Anne Captain', 'Obtain HM01 Cut for the gym entrance')
        elif (state.has_cascade_badge and not (state.badges & 4)
              and state.story_flags.get('hm_cut') is True
              and not any(any(m == 15 for m, _ in p.moves) for p in state.party)):
            task = Task(TaskType.USE_ITEM, 'HM01 Cut', 'Teach Cut into an empty compatible move slot')
        elif (state.has_cascade_badge and not (state.badges & 4)
              and state.story_flags.get('recovered_dig') is True
              and (('VERMILION CITY' not in self._visited_maps and state.map_bank != 9)
                   or state.map_name.startswith('SSANNE'))):
            task = Task(TaskType.NAVIGATE, 'Vermilion City', 'Continue south after opening the robbed-house path')
        elif (state.has_cascade_badge and not (state.badges & 4)
              and state.story_flags.get('hm_cut') is True):
            task = Task(TaskType.BATTLE, 'Lt. Surge', 'Prepare the party, open the switches, and earn Thunder Badge')
        if task:
            task.status = TaskStatus.ACTIVE
            task.budget = self._budget_within_run(
                self.config.task.default_budget)
            # A navigate task naming a map this run (or the persisted cache)
            # has NEVER actually visited is a genuinely different kind of
            # ask than a known hop: the planner has to discover that
            # territory's exits by trial and error, and on a cold cache that
            # can cost real, bounded-but-substantial steps - live-measured
            # 2026-08-23 (the "far Pewter jump" investigation): a target
            # like this failed the flat default budget twice in a row
            # (2x600 = 1200 steps) and still wasn't there, while the SAME
            # leg on a warm cache takes well under 100. Doubling the budget
            # for exactly this case - not every task - gives the planner
            # room to actually finish the one genuinely expensive class of
            # navigate task instead of burning two separate LLM replan
            # cycles rediscovering the same failure.
            #
            # has_visited_map() alone isn't enough, though - live-measured
            # 2026-08-24: `navigate: Route 2` got the FLAT (non-doubled)
            # budget because Route 2's own grid was already cached (from
            # some earlier, unrelated approach), yet still needed ~600
            # steps of genuine exploration through several intermediate
            # maps to find a route there from THIS run's starting point -
            # right at the edge of the flat budget, so it failed on every
            # single seed. has_known_route() catches that: it asks whether
            # a route from the CURRENT position is known, not just whether
            # the target itself has ever been seen by anyone. Either signal
            # alone can miss a genuinely expensive task; either one firing
            # is enough to justify the extra room.
            #
            # Neither signal is sufficient either, though - live-measured
            # 2026-08-24 (the closing 4-seed acceptance run): `navigate:
            # Pewter City` got the FLAT budget (both signals said "known")
            # and STILL failed 3 times in a row, on every seed, each retry
            # getting the exact same budget as the one that just failed.
            # "A route is known" only means a path EXISTS in the learned
            # graph - not that it's short. The graph has no notion of a
            # route's actual tile-length, so estimating that precisely
            # isn't attempted here; instead, react to what's actually
            # observed: if the SAME resolved target just failed, that is
            # direct, empirical evidence this task needs more room,
            # regardless of what the cache-based heuristics predicted going
            # in. Escalates with each consecutive failure of the same
            # target, capped at 3x so one stubborn task can't quietly eat
            # the whole run's remaining step budget.
            if (task.type == TaskType.NAVIGATE and self._nav_planner is not None):
                target_map = self._resolve_task_map(task)
                if target_map is not None and target_map == failed_target_map:
                    self._same_target_fail_streak += 1
                else:
                    self._same_target_fail_streak = 0
                if target_map is not None:
                    unknown = not (
                        self._nav_planner.has_visited_map(*target_map)
                        and self._nav_planner.has_known_route(*target_map)
                    )
                    task.budget = self._budget_within_run(
                        self.config.task.default_budget
                        * self._navigate_budget_multiplier(
                            unknown, self._same_target_fail_streak))

                # BACKWARD-STREAK GUARD.
                #
                # Live-measured (2026-09-01, guide_bridge_run.py, seed
                # 2024): the LLM can reason from a wrong belief about map
                # connectivity ("Pewter City is reachable via Route 22" -
                # it is not) and, once wrong, keeps re-targeting maps it
                # has already stood on this run while chasing the mistake
                # - 5 straight navigate tasks (Viridian City -> Route 22
                # -> Route 2 -> Viridian Forest -> Pewter City, the last
                # one finally correct but too late to finish in budget)
                # before it happened to land on the real route. Two of
                # four seeds in that measurement lost real depth to
                # exactly this.
                #
                # The obvious fix - reject any target behind the furthest
                # point reached - was deliberately NOT taken: this save
                # carries a party of 5 and only 2 Poke Balls, so a
                # legitimate need to backtrack (heal at a Center, restock
                # at a Mart) is real, and a blanket rule would block that
                # exactly as hard as it blocks the confused case. A
                # single revisit, or even two in a row, is left
                # completely alone - only a STREAK is evidence of
                # unproductive wandering rather than a deliberate errand.
                #
                # Deliberately a plain counter, not a verdict rendered to
                # the LLM about which routes are "good" or "dead ends" -
                # that exact idea was tried once already for the graph-
                # memory digest (see Planner Graph Memory notes) and had
                # to be walked back after two live bugs in the
                # classification itself. Counting requires no semantic
                # judgment about the LLM's reasoning at all, so it cannot
                # repeat that failure mode.
                #
                # _bearing_target() - already used by the (currently
                # dormant) goal-bearing feature - is exactly "the next
                # forward checkpoint map ahead of the furthest reached",
                # which is what a forced correction should aim at.
                # Silently does nothing if it returns None (nowhere
                # further forward is known yet, or the run reached the
                # end) rather than substituting a worse guess.
                if target_map is not None and target_map in self._maps_seen:
                    self._backward_streak += 1
                else:
                    self._backward_streak = 0
                if self._backward_streak > self.BACKWARD_STREAK_LIMIT:
                    forward_bn = self._bearing_target()
                    forward_name = MAP_NAMES.get(forward_bn) if forward_bn else None
                    if forward_name is not None:
                        print(f"[BACKWARD-STREAK GUARD] {self._backward_streak} "
                              f"consecutive revisited-map targets - overriding "
                              f"with a direct navigate to {forward_name}")
                        task = Task(type=TaskType.NAVIGATE, target=forward_name,
                                   reason="backward-streak guard: forcing forward progress",
                                   status=TaskStatus.ACTIVE,
                                   budget=self._budget_within_run(
                                       self.config.task.default_budget * 2))
                    self._backward_streak = 0
            self.current_task = task
            if task.type == TaskType.TALK and normalize(task.target) in ('BILL', 'SS ANNE CAPTAIN', 'CERULEAN ROCKET', 'NURSE'):
                task.budget = min(2000, self.config.max_steps - self.total_steps)
            if task.type == TaskType.BATTLE and normalize(task.target) == 'MISTY':
                task.budget = max(task.budget, min(10000, self.config.max_steps - self.total_steps))
            self.replan_count = 0
            print(f"[TASK] {task.to_prompt()} (budget: {task.budget})")

            # Notify clients of LLM response and new task
            if self.server:
                self.server.send_llm_response(response, {
                    "type": task.type.value,
                    "target": task.target,
                })
                self.server.send_task_update(
                    task_type=task.type.value,
                    target=task.target,
                    status="active",
                    steps=0,
                    budget=task.budget,
                )
        else:
            print("[WARN] Failed to parse task from LLM response")
            if self.server:
                self.server.send_llm_response(response, None)

    @staticmethod
    def _navigate_budget_multiplier(unknown: bool, same_target_fail_streak: int) -> int:
        """How many multiples of `default_budget` a navigate task should get.

        Combines two independent, imperfect signals rather than trusting
        either alone (both have been individually caught missing a
        genuinely expensive task live, 2026-08-24):
        - `unknown`: the cache-based heuristic (has_visited_map AND
          has_known_route) - a reasonable prior on the FIRST attempt, when
          there is no direct evidence yet.
        - `same_target_fail_streak`: how many times IN A ROW this exact
          resolved target has just failed - direct, empirical evidence a
          route being "known" in the graph doesn't mean it's short (the
          graph has no notion of a route's actual tile-length).

        Capped at 3x so one stubborn target can't quietly consume the
        whole run's remaining step budget while still giving real,
        escalating room on repeated failure."""
        multiplier = 1 + (1 if unknown else 0) + same_target_fail_streak
        return min(multiplier, 3)

    def _budget_within_run(self, budget: int) -> int:
        """Cut `budget` down so the task can still FAIL before the run ends,
        leaving room for at least one replan.

        _navigate_budget_multiplier caps its multiplier at 3x "so one
        stubborn task can't quietly eat the whole run's remaining step
        budget" - but that cap is measured against `default_budget`, not
        against the steps actually left, so it does not achieve what it
        says. With default_budget=600, a 2x task gets 1200 steps; a
        measurement run is 800 steps TOTAL. Any task issued in such a run
        is therefore mathematically incapable of failing.

        That is not theoretical. Measured 2026-09-02 across 13 real runs
        (guide_bridge_run.py, 800 steps): **not one task ever failed**, so
        `replan_on_failure` never fired once - the LLM's own self-correction
        path was dead code at these settings. The worst case was seed 42,
        which at step 285 issued `navigate: Viridian City` off the known
        wrong belief that Pewter is reachable via Route 22, got a 1200-step
        budget with 515 steps left, and spent the remaining 64% of the run
        on it with no way to be asked again. It physically walked into
        Pewter City at step 466 - the place it actually needed - and got no
        credit, because the task named somewhere else.

        The rule: no task may claim more than MAX_BUDGET_SHARE_OF_RUN of
        what is left, so there is always room for at least one more
        decision. MIN_NAVIGATE_BUDGET floors it so the tail of a run cannot
        churn out a burst of near-zero-budget tasks, each costing a real
        LLM call for a step or two of work.

        The reserve is FIXED, not a share of what remains. The first version
        of this took half the remaining steps, and that was wrong in both
        directions - measured 2026-09-02 on a 4-seed, 2000-step batch:

        * It scaled generosity with run length. The same wrong-world-model
          task (`navigate: Viridian City`, issued at step 285) got 257 steps
          in an 800-step run and 857 in a 2000-step one - 3.3x more rope
          purely because the run was longer. That is why the 2000-step batch
          scored WORSE than the 800-step one (seed 42: 7/11 -> 6/11).

        * It inverted the escalation ladder. _navigate_budget_multiplier
          escalates 1x->2x->3x on repeated failure precisely so a struggling
          task gets MORE room; half-of-remaining overrode it downward, so
          four consecutive attempts at the same cold leg got 743 -> 372 ->
          186 -> 150. The task that needed more was given less, every time.
          Seeds 7 and 1000 both died that way on `navigate: Route 4`, which
          is the gateway to Mt. Moon and therefore to Cerulean.

        A fixed reserve only binds near the END of a run, where budgets must
        shrink because there genuinely are not steps left. Everywhere else
        the ladder escalates as designed. On a full-length run
        (max_steps=20000) it never binds at all.
        """
        remaining = self.config.max_steps - self.total_steps
        if remaining <= 0:
            return budget
        return max(self.MIN_NAVIGATE_BUDGET,
                   min(budget, remaining - self.REPLAN_RESERVE))

    def _learning_replacement(self):
        # The summary's recipient can differ from the active battler (shared
        # XP after switching). Read it only when the learning handler calls us.
        party = self.state_reader.read().party
        slot = self.emulator.read_memory(0x0203B16C)
        return battle.move_to_forget(party[slot]) if 0 <= slot < len(party) else None

    def _fail_misty_preparation(self, reason):
        task = self.current_task
        task.status = TaskStatus.FAILED
        self.planner.record_task_result(task, success=False, steps=task.steps_taken,
                                        failure_reason=reason)
        self.metrics.log_task(task_type=task.type.value, target=task.target,
                              success=False, steps=task.steps_taken, failure_reason=reason)
        print(f'[PREPARATION BLOCKED] {reason}', flush=True)

    def _prepare_misty_step(self, state: GameState):
        """Heal and train the Water counter before attempting Cascade Badge.

        Uses the same navigator and battle executor as ordinary tasks. Grass
        is read from metatile behaviors, not a separate scripted walking loop.
        Returns None when ready to approach the leader.
        """
        in_gym = (state.map_bank, state.map_num) == (7, 5)
        if state.in_battle and in_gym:
            self._misty_in_attempt = True
        elif not state.in_battle and getattr(self, '_misty_in_attempt', False):
            # gBattleOutcome: verified 0 during battle, 1 after victory,
            # 2 after a gym loss, 4 after fleeing a wild encounter. Position
            # alone misses losses during the pre-whiteout map transition.
            outcome = self.emulator.read_memory(0x02023E8A)
            if outcome in (1, 2):
                self._misty_in_attempt = False
                if outcome == 2:
                    self._misty_losses = getattr(self, '_misty_losses', 0) + 1
        if getattr(self, '_misty_losses', 0) >= 2:
            self._fail_misty_preparation('Two gym losses this run; revise the strategy before retrying Misty')
            return state
        counters = set(battle.types_effective_against(battle.GYM_LEADER_TYPES['Misty']))
        candidates = [(i, p) for i, p in enumerate(state.party)
                      if counters.intersection(battle.species_types(p.species_id))]
        if not candidates:
            candidates = list(enumerate(state.party))
        if not candidates:
            self._fail_misty_preparation('No party available to prepare for Misty')
            return state
        slot, counter = max(candidates, key=lambda ip: ip[1].level)
        target_level = max(battle.GYM_LEADER_TEAM_LEVELS['Misty']) + 2
        if counter.species_id == 25:
            # FireRed's level-up learnset: Thunderbolt at 26. It supplies a
            # reliable Water counter even if an old run lost ThunderShock.
            target_level = max(target_level, 26)
        training = self.config.train_when_underleveled and counter.level < target_level
        self._counter_training = training
        if state.in_battle:
            return self._navigate_step(state, (3, 22))
        if counter.level < target_level and not self.config.train_when_underleveled:
            self._fail_misty_preparation(f'{counter.species_name} needs level {target_level}; training is disabled')
            return state
        if not training and not battle.has_water_counter_move(counter):
            self._fail_misty_preparation(
                f'{counter.species_name} level {counter.level} lacks a damaging Water-counter move; '
                'repair the moveset before entering Misty\'s gym')
            return state
        healing = (counter.current_hp * 10 <= counter.max_hp * 7 or counter.status
                   or not any(pp > 0 and mid in battle.MOVE_DATA and battle.MOVE_DATA[mid][1] > 0
                              for mid, pp in counter.moves))
        if not training:
            healing |= not battle.has_water_counter_move(counter, require_pp=True)
        if not training and (state.map_bank, state.map_num) != (7, 5):
            healing |= any(p.current_hp < p.max_hp for p in state.party)
        if healing:
            self._counter_heal_pending = True
        if getattr(self, '_counter_heal_pending', False):
            if (state.map_bank, state.map_num) == (7, 3) and not battle.needs_healing(state.party):
                self._counter_heal_pending = False
            else:
                return self._navigate_step(state, (7, 3))
        if slot != 0:
            changed = self.emulator.set_party_lead(
                slot, lambda: [p.species_id for p in self.state_reader.read().party])
            print(f'  [LEAD] {counter.species_name} selected={changed}', flush=True)
            return self.state_reader.read()
        if not training:
            return None
        if (state.map_bank, state.map_num) != (3, 22):
            return self._navigate_step(state, (3, 22))
        self.state_reader.read_walkable_grid()
        grass = self.state_reader.encounter_tiles
        xy = (state.player_x, state.player_y)
        # A nearby pair supports repeat encounters without walking off-map.
        from .frontier import bfs_distance
        grid = self.state_reader.read_walkable_grid()[0]
        blocks = self.state_reader.terrain_blocks
        choices = [(bfs_distance(grid, xy, {tile}, blocks), tile)
                   for tile in grass if tile != xy]
        reachable = [(distance, tile) for distance, tile in choices if distance is not None]
        if not reachable:
            return self._navigate_step(state, (3, 22))
        _, tile = min(reachable)
        return self._navigate_step(state, (3, 22, *tile))

    def _resolve_battle_map(self, task: Task) -> Optional[tuple]:
        """(bank, num) of the GYM a `battle` task's named leader stands in.

        Until now every task type except NAVIGATE fell through to the RL
        policy - i.e. semi-random button presses, since that policy was
        measured not to out-navigate random weights. That never mattered,
        because across the whole project's run history 808 of 808 tasks
        issued were `navigate`; the LLM had never been asked a non-navigation
        question (828 of 828 objectives were "Reach <somewhere>"). Once the
        NEXT TARGET line stopped pointing past a pending gym, the model
        started emitting `battle | Misty` - and it would have flailed.

        A gym-leader battle has a place attached to it, so the honest first
        step is to reuse the machinery that already works: resolve the leader
        to their gym map and let the frontier planner walk there, fighting
        anything that starts on the way (_navigate_step auto-engages trainer
        battles through the real battle executor).

        The leader -> gym mapping comes from the guide's own `battles` lists
        rather than a new hand-written table, so it cannot drift from the data
        the prompt already reasons about. Returns None for a non-gym trainer -
        those leave no durable RAM flag to verify anyway (see
        TaskChecker._check_battle) and stay on the old path.
        """
        if task.type != TaskType.BATTLE or not task.target:
            return None
        wanted = normalize(task.target)
        if not wanted:
            return None
        for key, entry in GUIDE.items():
            for b in (entry.get("battles") or []):
                if b.startswith("Gym Leader "):
                    who = b[len("Gym Leader "):]
                elif b.startswith("Leader "):
                    who = b[len("Leader "):]
                else:
                    continue
                # "Misty" must match `battle | Misty`, and the guide's own
                # "Gym Leader Misty" spelling, without matching a substring
                # of some other name.
                if normalize(who) != wanted:
                    continue
                val = self.task_checker.location_map.get(normalize(f"{key} GYM"))
                if val is not None:
                    return (val >> 8, val & 0xFF)
        return None

    def _resolve_task_map(self, task: Task) -> Optional[tuple]:
        """(bank, num) for a NAVIGATE task's free-text target, via the same
        location table TaskChecker uses to verify completion (all 425 verified
        map names), so "does this resolve" and "did we arrive" agree. None if
        the LLM named something not in that table (a building room, a vague
        phrase) - the caller then falls back to the RL policy."""
        val = self.task_checker.location_map.get(normalize(task.target))
        if val is None:
            return None
        return (val >> 8, val & 0xFF)

    def _handle_trainer_battle(self, state: GameState) -> GameState:
        """Fight one turn of a trainer/Safari battle for real - type
        effectiveness + STAB move choice (tesserack.battle), not the old
        A-mash. `_handle_battle` already covers wild encounters (flee/catch);
        this is the sibling for the ones that cannot be fled.

        Active battler on each side is "first party slot with HP > 0"
        (battle.active_slot) - correct as long as this executor is the only
        thing choosing switches, since it always sends out the first healthy
        slot on a faint (fight_with_move -> send_out_healthy), matching the
        assumption. A voluntary switch is not implemented, so it never
        desyncs that invariant. If either side's active mon cannot be
        determined (e.g. enemy_party didn't populate this read), falls back to
        a bare A press rather than raising - keeps a battle moving instead of
        crashing on an edge case.
        """
        p_idx = battle.active_slot(state.party)
        e_idx = battle.active_slot(state.enemy_party)
        if p_idx is not None and getattr(self.emulator, 'resolve_move_learning', lambda slot: False)(
                self._learning_replacement):
            return self.state_reader.read()
        if p_idx is None or e_idx is None:
            # NOTE (2026-08-31): e_idx is None most commonly because the
            # WHOLE enemy team just fainted - a win. Two attempts at
            # "clear harder" here (a single _clear_stuck_dialog call, then
            # a 10x loop of it) made zero live difference - the real cause,
            # found by screenshot, is a STALE in_battle RAM flag: the
            # screen was already back in the ordinary overworld while the
            # flag stayed pinned true, so no amount of pressing A here was
            # ever going to help. Worse, this is the EXACT anti-pattern
            # already documented and rejected once before in
            # _navigate_step's own stale-flag watchdog: A near a just-
            # defeated trainer TALKS TO THEM, reopening dialogue forever -
            # strictly worse than doing nothing. The real fix is the
            # watchdog itself (see _battle_watchdog / _navigate_step),
            # which stops calling this method at all once the flag is
            # known stale, rather than trying to press through it here.
            # Left as a single bare A press for the case this WAS meant
            # for - a genuine transient read glitch (e.g. enemy_party not
            # populated yet on the very first frame of a fresh battle).
            self.emulator.press(
                "a",
                hold_frames=self.config.emulator.action_hold_frames,
                release_frames=self.config.emulator.action_release_frames,
            )
            self.emulator.step(24)
            return self.state_reader.read()

        # FORCED-SWITCH WATCHDOG.
        #
        # fight_with_move sends out a replacement only when the fainted count
        # goes UP *within one of its own calls* (`fainted_now >
        # fainted_before`). That edge is missed whenever the lead faints at a
        # call boundary - on the enemy's action, or after that call took its
        # snapshot. The prompt persists across calls, but the next call
        # recomputes `fainted_before` with the lead already down, so the
        # counts match and the send-out never fires.
        #
        # Measured live 2026-09-02 on Route 3: MANKEY 0/35 with CHARMANDER
        # 33/33, PIKACHU 30/30, RATTATA 15/15 and KAKUNA 18/18 all healthy,
        # against a CATERPIE 9 and METAPOD 9 with two of the trainer's four
        # already knocked out. Byte-identical state at steps 145, 245, 345 and
        # final - 300+ steps frozen in a battle it was winning. All four cold
        # seeds died this way, which is what actually blocks Cerulean.
        #
        # Deliberately a STALL detector, not "any member is fainted". That
        # level-triggered condition was tried twice before and is documented
        # in fight_with_move/escape_battle as wrong: it stays true for the
        # rest of the battle once anyone has fainted, so it fires every turn
        # and tries to switch into the Pokemon already on the field, which
        # the game refuses - the party screen never advances. Requiring the
        # WHOLE battle to sit unchanged for several turns cannot mistake a
        # normal turn for a stuck prompt, and matches the idiom already
        # proven by _battle_watchdog: detect the stall, never assume the
        # screen.
        sig = (tuple(p.current_hp for p in state.party),
               tuple(e.current_hp for e in state.enemy_party))
        if sig == self._battle_sig:
            self._battle_no_progress += 1
        else:
            self._battle_sig, self._battle_no_progress = sig, 0
        # A WON battle is not a forced switch. Screenshot-diagnosed
        # 2026-09-04 on MT MOON 1F: every enemy at 0 HP (RATTATA 0/26,
        # RATTATA 0/26, ZUBAT 0/28) with in_battle still True - a stale flag
        # on a battle already won. Fainted members present and healthy ones
        # present, so the guard below matched and this fired into a finished
        # battle every ~5 steps: 91 CLUSTERED firings per run on three of
        # four seeds, each one pressing the party screen at nothing.
        #
        # _battle_watchdog already owns that case and was visibly counting
        # toward its limit (stall 6 -> 18 of 30) while this thrashed. So
        # require a LIVE enemy: a forced switch only exists in a battle still
        # being fought.
        # ONCE PER BATTLE. A genuine forced switch needs exactly one send-out;
        # anything beyond that is this watchdog fighting the game.
        #
        # Screenshot-diagnosed 2026-09-04 on MT MOON 1F: the screen was an
        # ORDINARY battle menu - "What will CHARMELEON do?", cursor on FIGHT,
        # Charmeleon out at 18/47 against a lone ONIX on 17 HP. No forced
        # switch existed. But two party members had fainted EARLIER, so the
        # guard below matched, and send_out_healthy's cursor walk (UP x6,
        # LEFT x2, then DOWN x n) lands on POKEMON in the 2x2 menu - so every
        # ~5 steps it reopened the switch screen and fight_with_move never
        # landed an attack. 91 clustered firings per run: the freeze it
        # detected was the freeze it caused.
        #
        # Measured with it fully disabled: depth is UNCHANGED (9/11 on all
        # four seeds, same final maps), so it is not load-bearing for the
        # cases these runs hit. Kept anyway, capped, because the bug it covers
        # is real and screenshot-verified - fight_with_move's faint detection
        # is edge-triggered within one call, so a faint at a call boundary
        # leaves the prompt up with nobody sent out (555 of 600 steps on one
        # Route 3 tile, cc6f3ba). Four seeds not hitting it is not proof it
        # cannot happen.
        if (self._battle_no_progress >= self.FORCED_SWITCH_STALL_LIMIT
                and not self._fs_fired_this_battle
                and any(e.current_hp > 0 for e in state.enemy_party)
                and any(p.current_hp == 0 for p in state.party)
                and any(p.current_hp > 0 for p in state.party)):
            print("  [FORCED-SWITCH] battle unchanged for "
                  f"{self._battle_no_progress} turns with a fainted member - "
                  "sending out a healthy replacement")
            self.emulator.send_out_healthy(
                lambda: [p.current_hp for p in self.state_reader.read().party])
            self._fs_fired_this_battle = True
            self._battle_no_progress = 0
            self._battle_sig = None
            return self.state_reader.read()

        player_mon, enemy_mon = state.party[p_idx], state.enemy_party[e_idx]
        move_idx = battle.choose_move_index(
            player_mon.moves,
            battle.species_types(player_mon.species_id),
            battle.species_types(enemy_mon.species_id),
            attacker_level=player_mon.level,
            defender_hp=enemy_mon.current_hp,
            disabled_move=getattr(self.state_reader, 'read_disabled_move', lambda _: 0)(p_idx),
        )
        self.emulator.fight_with_move(
            move_idx,
            is_in_battle=lambda: self.state_reader.read().in_battle,
            party_hp=lambda: [p.current_hp for p in self.state_reader.read().party],
            replacement_slot=self._learning_replacement,
        )
        return self.state_reader.read()

    def _evolution_step(self):
        """Advance a post-battle evolution scene; None when none is showing.

        The scene reads as in_battle with every enemy fainted, so without this
        the stale-flag watchdog drained it with B (cancelling the evolution),
        and navigation then pressed only directions at "stopped evolving!",
        which the scene ignores: 11,588 and 13,083 frozen steps on seeds 7
        and 42 (2026-09-21), and no Charmander evolved on any seed. It must
        run before anything else that can press B in the same step.
        """
        advance = getattr(self.emulator, 'advance_evolution_scene', None)
        if advance is None or not advance():
            return None
        return self.state_reader.read()

    def _clear_stuck_dialog(self, state: GameState) -> GameState:
        """Dismiss aftermath without reopening the adjacent NPC's dialogue.

        Deliberate interactions belong to the navigation action. Recovery
        uses B: A repeatedly reopens the scientist's text after taking a fossil.
        """
        for _ in range(12):
            self.emulator.press(
                "b",
                hold_frames=self.config.emulator.action_hold_frames,
                release_frames=self.config.emulator.action_release_frames,
            )
            self.emulator.step(16)
        return self.state_reader.read()

    def _battle_watchdog(self, state: GameState) -> GameState:
        """Detect a STALE in_battle flag and drain its aftermath, updating
        self._battle_stale/_battle_stall so the caller can tell a genuinely
        live battle from a lying flag. Extracted from _navigate_step
        (2026-08-31) so a caller that does NOT go through _navigate_step -
        e.g. lab/scripts/battle_stress_run.py's own hand-rolled loop - gets
        the same protection instead of calling _handle_trainer_battle
        forever on a battle that is really already over. Confirmed live
        this exact way: a screenshot at the stuck point showed the ordinary
        overworld, player fully in control, while in_battle still read True
        - no amount of pressing through _handle_trainer_battle was ever
        going to fix a flag the game itself was not clearing.

        `in_battle` comes from four battle-scratch bytes, and its own comment
        records they were verified against a WILD battle: zero in the
        overworld, non-zero during, zero after. After some TRAINER battles at
        least one stays non-zero, and since "any one being set counts as
        in-battle" the flag pins true FOREVER.

        Measured on MT MOON B 2F: the agent wins, the screen returns to the
        overworld showing "Darn it all! My associates won't stand for this!",
        and RAM still says in_battle. Because this branch runs first, every
        step routes into the battle handler - which, with all enemies
        fainted, only presses a bare A - so navigation never resumes. 515 of
        600 steps burned that way, looking exactly like a fifth menu hang.

        Proven stale rather than assumed: from that state, 12 A presses and
        12 B presses changed nothing, but four DIRECTION presses walked the
        player to another tile AND through a warp to a different floor,
        while in_battle stayed true throughout.

        The invariant this leans on is airtight: you cannot walk around the
        overworld during a battle. So if nothing about the battle has
        changed for many consecutive steps - no HP moving on either side, no
        position change - the flag is not describing a real battle, and the
        right move is to try navigating. If a battle IS somehow still live,
        a direction press only nudges the battle cursor and the next step
        re-enters this branch, so the cost of being wrong is one step.
        A real battle ALWAYS has at least one live enemy. That is the clean
        discriminator, and it is what the latch keys off.
        """
        # The signature this method's own docstring describes: "nothing about
        # the battle has changed - no HP moving on either side, no position
        # change". Until 2026-09-02 the code did NOT implement that; it keyed
        # only on "every enemy is at 0 HP", so a stale flag accompanied by a
        # LIVE-LOOKING enemy reset the latch every single step and could never
        # be counted.
        #
        # That hole is not hypothetical. Measured twice while testing the
        # training gate: in_battle=True with enemy RATTATA reading 15/15, both
        # sides' HP frozen and the player pinned for 400 and 600 steps. The
        # forced-switch watchdog in _handle_trainer_battle missed it too - that
        # one requires a FAINTED party member, and nothing had fainted. So a
        # stale flag with an apparently live enemy was invisible to both.
        #
        # What creates such a flag is still unknown (a successful catch is the
        # leading suspect - a caught Pokemon stays in enemy_party at full HP -
        # but the probe written to confirm that never got a catch to land, so
        # it stays a hypothesis). This does not depend on the cause: a battle
        # in which NOTHING moves for BATTLE_STALL_LIMIT steps is not a battle.
        sig = (tuple(p.current_hp for p in state.party),
               tuple(p.current_hp for p in state.enemy_party),
               state.player_x, state.player_y)
        frozen = (sig == self._battle_sig_wd)
        self._battle_sig_wd = sig

        live_enemy = any(p.current_hp > 0 for p in state.enemy_party)
        if not state.in_battle:
            self._fs_fired_this_battle = False
        if not state.in_battle or (live_enemy and not frozen):
            # A genuine battle is running (or the flag cleared honestly): drop
            # any latch, so a real fight later is never skipped even while the
            # underlying flag remains broken.
            self._battle_stale = False
            self._battle_stall = 0
            self._battle_stale_steps = 0
        elif state.in_battle:
            # THE LATCH MUST NOT BE ABLE TO SEAL ITSELF IN.
            #
            # Release needs `live_enemy and not frozen`. A REAL battle whose
            # menu is stuck is frozen by definition - no HP moves - so it
            # latches at BATTLE_STALL_LIMIT even with a live enemy. Once
            # latched, _navigate_step skips _handle_trainer_battle, which is
            # the only code that would press anything at that menu, so nothing
            # changes, so `frozen` stays true: the latch creates the very
            # condition that sustains it. Screenshot-confirmed on MT MOON 1F
            # (17,17) - live trainer battle, ZUBAT 28/28, party screen stuck
            # on "already in battle!", 221 steps and climbing.
            #
            # There is NO local signal that separates that from the genuinely
            # stale flag this latch exists for: both read in_battle=True with
            # a live-looking enemy and everything frozen, including position
            # (the measured stale cases had the player pinned too). So do not
            # try to tell them apart - TEST the hypothesis periodically
            # instead. While latched with a live enemy, spend ONE step every
            # STALE_RECHECK_INTERVAL inside the real battle handler. If the
            # flag really is stale that costs ~1.7% of steps (against the
            # 515/600 this latch was introduced to stop). If the battle is
            # real, that press moves HP, `frozen` goes false on the next step,
            # and the release above un-latches on its own.
            if self._battle_stale and live_enemy:
                self._battle_stale_steps += 1
                if self._battle_stale_steps >= self.STALE_RECHECK_INTERVAL:
                    self._battle_stale_steps = 0
                    return self._handle_trainer_battle(state)
            # in_battle set with every enemy at 0 HP. Briefly this is just the
            # battle-end sequence, which resolves on its own in a few steps, so
            # it is counted rather than acted on immediately.
            self._battle_stall += 1
            if self._battle_stall >= self.BATTLE_STALL_LIMIT and not self._battle_stale:
                self._battle_stale = True
                # Drain the post-battle text with B, NEVER A.
                #
                # `_clear_stuck_dialog` was tried here first and made things
                # strictly worse - fully frozen, where the latch alone had at
                # least been moving. It presses A, and the trainer we just beat
                # is standing right next to us: A at an NPC TALKS TO THEM,
                # reopening the dialogue every time, so the player could never
                # get a step in. B is the safe key for this, as escape_battle
                # already documents - it advances text and backs out of
                # submenus but never selects anything.
                for _ in range(12):
                    self.emulator.press("b", hold_frames=6, release_frames=5)
                    self.emulator.step(12)
                state = self.state_reader.read()
        return state

    def _navigate_step(self, state: GameState, target: tuple) -> GameState:
        """One step of RAM-grounded, planner-driven navigation toward `target`.

        The LLM decides WHAT to do (the task); this decides HOW to walk there,
        via the FrontierPlanner's BFS over the RAM collision grid - measured
        this session, the trained RL policy does not reliably navigate even to
        reward-adjacent targets, while RAM-grounded planning does.

        Trainer battles and dialogs are the two things a directions-only
        planner cannot get past on its own (found traversing Viridian Forest
        this session - a battle ending in "X fainted...(A)" froze it). Dialogs
        are cleared below by tapping B when stuck; battles are fought for real
        via _handle_trainer_battle.
        """
        evolved = self._evolution_step()
        if evolved is not None:
            return evolved
        if (not state.in_battle and 'POKEMON CENTER 1F' in state.map_name
                and battle.needs_healing(state.party)):
            stand = self.emulator.NURSE_STAND_TILE
            if (state.player_x, state.player_y) == stand:
                npcs = {(x, y) for _, x, y in self.state_reader.read_object_events()}
                if self.emulator.NURSE_TILE in npcs:
                    healed = self.emulator.heal_at_counter(
                        lambda: [(p.current_hp, p.max_hp) for p in self.state_reader.read().party],
                        lambda: (self.state_reader.read().player_x, self.state_reader.read().player_y),
                        lambda: self.emulator.press('up', hold_frames=8, release_frames=8),
                        party_ready=lambda: not battle.needs_healing(self.state_reader.read().party))
                    result = self._clear_stuck_dialog(self.state_reader.read())
                    print(f'  [HEAL] complete={healed}', flush=True)
                    return result
            target = (state.map_bank, state.map_num, *stand)
        if self._nav_planner is None:
            self._nav_planner = FrontierPlanner()
            # Pure ROM map topology, never playthrough-dependent - safe to
            # reuse across runs (see frontier._graph_cache_version). A
            # missing/version-mismatched cache just leaves a fresh planner,
            # exactly as before this existed.
            self._nav_planner.load_cache()
        self._nav_planner.set_target(*target)

        if getattr(self.emulator, 'forced_switch_pending', lambda: False)():
            self.emulator.send_out_healthy(
                lambda: [p.current_hp for p in self.state_reader.read().party])
            return self.state_reader.read()
        state = self._battle_watchdog(state)

        # LATCHED, deliberately. The first version reset this counter whenever
        # the player's position changed - which meant every successful step
        # re-armed the full penalty, and the agent crawled one tile per ~30
        # steps (measured: walk 74 -> 90 over 600 steps). Once the flag is
        # known to be lying it stays discredited until a live enemy actually
        # appears.
        if state.in_battle and not self._battle_stale:
            # Wild encounters are already fled/caught by the caller's
            # _handle_battle before this runs; in-battle here means a trainer
            # (or Safari) battle that cannot be fled.
            self._nav_stuck_steps = 0
            return self._handle_trainer_battle(state)

        action = self._nav_planner.act(state, self.state_reader)
        field_locked = getattr(self.emulator, 'navigation_ui_active', lambda: False)()
        before = (state.player_x, state.player_y)
        if action:
            self.emulator.press(
                action,
                hold_frames=self.config.emulator.action_hold_frames,
                release_frames=self.config.emulator.action_release_frames,
                frame_skip=self.config.emulator.frame_skip,
            )
        else:
            self.emulator.step(self.config.emulator.frame_skip or 4)

        # Poll for the move to register before reading further. A tile step
        # updates position ~16 frames after a press, and that lag varies; a
        # fixed-delay read occasionally sees the pre-move tile and the planner
        # learns a false wall from it - measured this session as the actual
        # cause of the Viridian Forest stall, not a RAM gap.
        new_state = self.state_reader.read()
        for _ in range(6):
            if (new_state.player_x, new_state.player_y) != before or new_state.in_battle:
                break
            self.emulator.step(8)
            new_state = self.state_reader.read()

        # Stuck off-battle for several steps running is almost certainly a
        # dialog or forced-switch prompt that no direction press can dismiss -
        # see _clear_stuck_dialog.
        if (new_state.player_x, new_state.player_y) == before and not new_state.in_battle:
            self._nav_stuck_steps += 1
            if self._nav_stuck_steps >= 3 and (getattr(self, '_legacy_dialog_guard', False) or field_locked or getattr(
                    self.emulator, 'navigation_ui_active', lambda: False)()):
                new_state = self._clear_stuck_dialog(new_state)
                self._nav_stuck_steps = 0
                # Those stuck steps were almost certainly a text box eating
                # directional input, and the planner already recorded them as
                # BLOCKED - it learns a block after 2 failed presses while
                # this clearer only runs after 3 stuck steps, so false blocks
                # always land first. Drop this tile's, or a dialogue leaves
                # permanent phantom walls behind it.
                #
                # Measured 2026-09-04: a whiteout ends with "You scurried to a
                # Pokemon Center!" on screen and the player at (7,4) in front
                # of the counter; three false blocks box that tile in (the
                # counter above is a real wall) and the run ends thrashing
                # there, wasting the free full heal the whiteout just granted.
                # Walking to the same tile with no dialogue up leaves cleanly
                # in 5 steps, so the room is not a trap - the false blocks are.
                if self._nav_planner is not None:
                    dropped = self._nav_planner.forget_blocked_at(
                        new_state.map_bank, new_state.map_num, *before)
                    if dropped:
                        print(f"  [DIALOG-UNBLOCK] dropped {dropped} block(s) "
                              f"learned at {before} while text was up")
        else:
            self._nav_stuck_steps = 0

        return new_state

    def _execute_task_step(self, state: GameState):
        """Execute one step of the current task."""
        task = self.current_task
        if not task:
            return

        # Check completion
        if self.task_checker.is_completed(task, state):
            task.status = TaskStatus.COMPLETED
            print(f"[OK] Task completed: {task.to_prompt()} ({task.steps_taken} steps)")

            self.planner.record_task_result(task, success=True, steps=task.steps_taken)
            self.metrics.log_task(
                task_type=task.type.value,
                target=task.target,
                success=True,
                steps=task.steps_taken,
            )

            # Notify clients
            if self.server:
                self.server.send_task_update(
                    task_type=task.type.value,
                    target=task.target,
                    status="completed",
                    steps=task.steps_taken,
                    budget=task.budget,
                )

            # Check for checkpoint advancement
            self._check_checkpoint(state)
            return

        # Check budget
        if task.steps_taken >= task.budget:
            task.status = TaskStatus.FAILED
            print(f"[FAIL] Task budget exceeded: {task.to_prompt()}")

            self.planner.record_task_result(
                task,
                success=False,
                steps=task.steps_taken,
                failure_reason="Budget exceeded",
            )
            self.metrics.log_task(
                task_type=task.type.value,
                target=task.target,
                success=False,
                steps=task.steps_taken,
                failure_reason="Budget exceeded",
            )

            # Notify clients
            if self.server:
                self.server.send_task_update(
                    task_type=task.type.value,
                    target=task.target,
                    status="failed",
                    steps=task.steps_taken,
                    budget=task.budget,
                )
            return

        # Captured before the battle intervention for the same reason as in
        # the pure-RL loop: a catch grows the party between the two reads, so
        # rewarding against the post-battle state scores it as no change.
        reward_prev = state

        # Wild encounters freeze the player in place here exactly as they do
        # in the pure-RL loop, and a task budget drains while nothing moves.
        if self._handle_battle(state):
            state = self.state_reader.read()

        # NAVIGATE tasks whose target resolves to a known map are driven by
        # the frontier planner, not the RL policy - see _navigate_step. No
        # experience is stored for these steps: the action was not sampled
        # from the policy's own distribution, so training on it would bias
        # REINFORCE off-policy. Every other task type (catch/train/battle/buy/
        # use_item/talk), and any navigate target the planner can't resolve
        # (a room name, a vague phrase), still runs through the policy exactly
        # as before.
        # A gym-leader `battle` task resolves to that leader's gym and is
        # driven by the planner too - see _resolve_battle_map. Everything
        # still unresolved (a non-gym trainer, catch/train/buy/use_item/talk,
        # or a navigate target the planner can't place) keeps the old policy
        # path exactly as before.
        if task.type == TaskType.NAVIGATE:
            nav_target = self._resolve_task_map(task)
        else:
            nav_target = self._resolve_battle_map(task)
            if nav_target == (7, 5) and nav_target == (state.map_bank, state.map_num):
                npc = self.state_reader.read_object_template(3)
                if npc is not None:
                    nav_target = (*nav_target, *npc)
        evolved = self._evolution_step()
        prepared = (self._prepare_misty_step(state)
                    if evolved is None and task.type == TaskType.BATTLE
                    and normalize(task.target) == 'MISTY'
                    else None)
        from .story import needs_fossil_interaction
        if evolved is not None:
            prepared = evolved
        elif task.type == TaskType.BATTLE and normalize(task.target) == 'LT SURGE':
            from .story import surge_step
            prepared = surge_step(self, state)
        elif task.type == TaskType.USE_ITEM and normalize(task.target) == 'HM01 CUT':
            if not getattr(task, '_cut_attempted', False):
                task._cut_attempted = True
                self.emulator.teach_cut_empty_slot(self.state_reader.read)
            prepared = self.state_reader.read()
        elif task.type == TaskType.TALK and normalize(task.target) == 'BILL':
            from .story import help_bill_step
            prepared = help_bill_step(self, state)
        elif task.type == TaskType.TALK and normalize(task.target) == 'SS ANNE CAPTAIN':
            from .story import captain_step
            prepared = captain_step(self, state)
        elif task.type == TaskType.TALK and normalize(task.target) == 'CERULEAN ROCKET':
            from .story import rocket_step
            prepared = rocket_step(self, state)
        elif task.type == TaskType.TALK and normalize(task.target) == 'NURSE':
            from .story import nurse_step
            prepared = nurse_step(self, state)
        elif needs_fossil_interaction(self, state):
            from .story import fossil_step
            prepared = fossil_step(self, state)
        elif (task.type == TaskType.NAVIGATE and normalize(task.target) == 'VERMILION CITY'
              and state.story_flags.get('recovered_dig') is True):
            from .story import vermilion_step
            prepared = vermilion_step(self, state)
        elif task.type == TaskType.NAVIGATE and normalize(task.target) == 'VERMILION CITY GYM':
            from .story import vermilion_gym_step
            prepared = vermilion_gym_step(self, state)
        if task.status != TaskStatus.ACTIVE:
            return
        if prepared is not None:
            new_state = prepared
            action = "none"
            state_enc = task_enc = None
        elif nav_target is not None:
            new_state = self._navigate_step(state, nav_target)
            action = "none"       # only used for the `moved` log line below
            state_enc = task_enc = None
        else:
            # Get action from policy network
            action = self.policy.select_action(
                state, task, self.epsilon, exclude=self._excluded_actions
            )

            # Store experience (before action)
            state_enc = self.policy.encode_state(state)
            task_enc = self.policy.encode_task(task)

            # Execute action. This used to call press() bare, ignoring the
            # configured frame counts - at the 8-frame default a direction
            # change only turns the character, so navigate tasks burned their
            # whole budget without the player moving.
            if action != "none":
                self.emulator.press(
                    action,
                    hold_frames=self.config.emulator.action_hold_frames,
                    release_frames=self.config.emulator.action_release_frames,
                    frame_skip=self.config.emulator.frame_skip,
                )
            else:
                self.emulator.step(self.config.emulator.frame_skip or 4)
            new_state = self.state_reader.read()

        breakdown, fired = None, []
        reward = 0.0
        # Honour reward_mode here too; previously this path only ever applied
        # shaping, so a "unit_tests" run scored nothing and logged nothing.
        if self.config.reward_mode in ("unit_tests", "mixed"):
            r_ut, breakdown, fired = self.unit_rewarder.reward(reward_prev, new_state)
            reward += r_ut
        if self.config.reward_mode in ("shaping", "mixed"):
            reward += self._compute_reward(reward_prev, new_state, task)

        # Store experience - policy-chosen actions only (see above).
        if state_enc is not None:
            new_state_enc = self.policy.encode_state(new_state)
            exp = Experience(
                state_encoding=state_enc,
                task_encoding=task_enc,
                action=ACTION_TO_IDX[action],
                reward=reward,
                next_state_encoding=new_state_enc,
                done=False,
            )
            self.policy.store_experience(exp)

        task.steps_taken += 1
        self.total_steps += 1

        # Same learning curve as the pure-RL path. Logging lived only in that
        # branch, so hierarchical runs reported a flat 0.00 total reward and
        # zero maps visited no matter what the agent did.
        self.metrics.log_step_reward(
            step=self.total_steps,
            reward=reward,
            breakdown=breakdown,
            fired=fired,
            moved=(state.player_x, state.player_y)
                  != (new_state.player_x, new_state.player_y),
            map_name=new_state.map_name,
            loss=self._last_loss,
            epsilon=self.epsilon,
        )

        # Progress indicator
        if self.total_steps % 100 == 0:
            print(f"  Step {self.total_steps}, Task: {task.steps_taken}/{task.budget}")

    def _annotate_visited(self, state: GameState):
        """Record the player's tile as visited and attach the local visited
        patch to `state` for encode_state. The centre (the agent's own tile) is
        marked visited first, so it always reads 1.0; neighbours reflect history.
        Keys are (bank, num, x, y) - visitation is per exact tile per map.
        """
        r = StateReader.COLLISION_RADIUS
        bank, num = state.map_bank, state.map_num
        px, py = state.player_x, state.player_y
        v = self._visited
        v.add((bank, num, px, py))
        state.local_visited = tuple(
            1.0 if (bank, num, px + dx, py + dy) in v else 0.0
            for dy in range(-r, r + 1) for dx in range(-r, r + 1)
        )

    def _bearing_target(self):
        """(bank, num) of the next FORWARD progression map: the first checkpoint
        map, in CHECKPOINTS order, that comes AFTER the furthest one the agent
        has already stood on this run. Keyed on maps-seen (not
        _reached_checkpoints) because vectorized workers never run
        _check_checkpoint.

        Ordering by progress is what keeps the target ahead. The old rule -
        "first checkpoint map not yet seen" - aimed BACKWARD from a mid-game
        start: CHECKPOINTS lists Viridian City (cp2) before Route 2 (cp3), so
        from the Route-2 start (Route 2 seen, Viridian City not) it pointed
        south to Viridian City and fought the exploration reward. Anchoring to
        the furthest map already reached skips everything behind the agent."""
        map_cps = [(i, self._name_to_map.get(cp["map_visited"]))
                   for i, cp in enumerate(CHECKPOINTS) if cp.get("map_visited")]
        frontier = -1
        for i, bn in map_cps:
            if bn is not None and bn in self._maps_seen:
                frontier = i
        for i, bn in map_cps:
            if i > frontier and bn is not None and bn not in self._maps_seen:
                return bn
        return None

    def _progression_bonus(self, start_bn, new_bn) -> float:
        """Bonus for entering `new_bn` when it is a NEW furthest progression map.

        The high-water mark is seeded from `start_bn` on the first call, so the
        starting map never scores; thereafter it advances only forward, so
        backtracking to an earlier progression map (or re-entering the furthest
        one) pays nothing. Mutates the mark. 0.0 when the reward is off, `new_bn`
        is not a progression map, or it is not past the frontier."""
        if self._progression_reward <= 0:
            return 0.0
        if self._max_progress_idx is None:
            self._max_progress_idx = self._progress_map_idx.get(start_bn, -1)
        idx = self._progress_map_idx.get(new_bn)
        if idx is not None and idx > self._max_progress_idx:
            self._max_progress_idx = idx
            return self._progression_reward
        return 0.0

    def _annotate_bearing(self, state: GameState):
        """Update the connectivity graph from the current map's connections AND
        warps, then set state.bearing = (dx, dy, available): a unit step toward
        the first hop on the shortest KNOWN route to the target map. The graph
        fills in as the agent explores, so distant targets become reachable
        (bearing available) only once a path through them has been seen.

        The graph is keyed by neighbour map -> hop descriptor. A connection hop
        is ('conn', direction) and its step is a compass unit; a warp hop is
        ('warp', None) and its step points at the nearest warp TILE that leads
        there on the current map. Warps are what let the route continue through
        gate buildings and cave mouths, which connections alone never cross.
        """
        cur = (state.map_bank, state.map_num)
        self._maps_seen.add(cur)
        warps = self.state_reader.read_warps()
        node = self._conn_graph.setdefault(cur, {})
        for d, b, n in self.state_reader.read_connections():
            node[(b, n)] = ("conn", d)
        for b, n, wx, wy in warps:
            node.setdefault((b, n), ("warp", None))   # never clobber a connection

        target = self._bearing_target()
        if target is None or cur == target:
            state.bearing = (0.0, 0.0, 0.0)
            return

        # BFS over the accumulated graph for the shortest route to the target.
        prev = {cur: None}
        q = deque([cur])
        while q:
            nd = q.popleft()
            if nd == target:
                break
            for nb, hop in self._conn_graph.get(nd, {}).items():
                if nb not in prev:
                    prev[nb] = (nd, hop)
                    q.append(nb)
        if target not in prev:
            state.bearing = (0.0, 0.0, 0.0)  # no known path yet
            return

        # Recover the FIRST hop (the edge leaving the current map): its child map
        # and how it is traversed.
        nd, first_child, first_hop = target, None, None
        while prev[nd] is not None:
            parent, hop = prev[nd]
            first_child, first_hop = nd, hop
            nd = parent
        kind, info = first_hop
        if kind == "conn":
            dx, dy = Addresses.CONNECTION_DIR.get(info, (0, 0))
        else:
            # Point at the nearest warp tile on THIS map that leads to the child.
            tiles = [(wx, wy) for b, n, wx, wy in warps if (b, n) == first_child]
            if not tiles:
                state.bearing = (0.0, 0.0, 0.0)
                return
            wx, wy = min(tiles, key=lambda t: abs(t[0] - state.player_x)
                         + abs(t[1] - state.player_y))
            dx = (wx > state.player_x) - (wx < state.player_x)
            dy = (wy > state.player_y) - (wy < state.player_y)
        state.bearing = (float(dx), float(dy), 1.0)

    def env_step(self, state: GameState, task: Optional[Task], epsilon: float):
        """One environment interaction, from a state to an Experience.

        This is the part shared by the single-process loop and the vectorized
        (multiprocess) workers in vectorized.py: handle any wild battle, pick
        an action, execute it, read the resulting state, and score the reward.
        It deliberately does NOT store the experience, train, log metrics, or
        broadcast to a server - the caller owns all of that, because those
        differ between the two callers (a worker ships the experience to the
        learner rather than storing and training locally).

        Extracted verbatim from the old _execute_pure_rl_step so the two paths
        cannot drift apart on reward-window semantics, which is exactly the
        class of bug (a persistent condition vs an event, or comparing against
        the wrong side of a battle) that this project has repeatedly hit.

        Returns (exp, new_state, action, reward, breakdown, fired, moved).
        """
        prev_state = state

        # The reward window must span the battle intervention, so this is
        # captured BEFORE _handle_battle changes the world. Catching a Pokemon
        # grows the party entirely between the two reads, so re-reading prev
        # afterwards made party_size_increased compare 6 > 6 and a successful
        # catch scored exactly zero - every time. battle_ended was swallowed
        # the same way for every auto-fled wild encounter.
        #
        # prev_state is still advanced past the battle, because the policy
        # must choose its action from the state it is actually in.
        reward_prev = state

        # Wild encounters otherwise pin the agent in place: directional input
        # moves the battle cursor rather than the player, so every step scores
        # the "stuck" penalty while nothing progresses. Trainer and Safari
        # battles cannot be fled and are left for the policy to play out.
        if self._handle_battle(prev_state):
            prev_state = self.state_reader.read()

        # Feature memory: record where we are and attach the visited patch so
        # the policy's encode_state can see explored vs unexplored ground.
        if self._use_memory:
            self._annotate_visited(prev_state)
        if self._use_bearing:
            self._annotate_bearing(prev_state)

        # Select action from policy
        action = self.policy.select_action(
            prev_state, task, epsilon, exclude=self._excluded_actions
        )

        # Encode state/task
        state_enc = self.policy.encode_state(prev_state)
        task_enc = self.policy.encode_task(task)

        # Execute action in emulator
        if action != "none":
            self.emulator.press(
                action,
                hold_frames=self.config.emulator.action_hold_frames,
                release_frames=self.config.emulator.action_release_frames,
                frame_skip=self.config.emulator.frame_skip,
            )
        else:
            self.emulator.step(self.config.emulator.frame_skip or 4)

        # Read new state
        new_state = self.state_reader.read()

        # Feature memory: was the tile we landed on new this run? Check BEFORE
        # marking it visited, then attach new_state's own visited patch.
        novelty = 0.0
        if self._use_memory:
            new_key = (new_state.map_bank, new_state.map_num,
                       new_state.player_x, new_state.player_y)
            nr = getattr(self.config, "novelty_reward", 0.0)
            if nr > 0 and new_key not in self._visited:
                novelty = nr
            self._annotate_visited(new_state)
        if self._use_bearing:
            self._annotate_bearing(new_state)

        # Compute reward based on mode
        reward = 0.0
        breakdown = None
        fired = []

        if self.config.reward_mode in ("unit_tests", "mixed"):
            r_ut, breakdown, fired = self.unit_rewarder.reward(reward_prev, new_state)
            reward += r_ut

        if self.config.reward_mode in ("shaping", "mixed"):
            # Reuse existing shaping reward with dummy task
            dummy = task or Task(type=TaskType.NAVIGATE, target="(pure_rl)")
            reward += self._compute_reward(prev_state, new_state, dummy)

        # Exploration bonus for stepping somewhere new (outside the guide reward
        # by design; see novelty_reward). Counted in the training signal but not
        # in the unit-test breakdown, so eval still measures guide reward only.
        reward += novelty

        # Progression bonus: pay once for reaching a new FURTHEST progression
        # map, so the signal rewards getting THROUGH the game rather than
        # farming local novelty.
        reward += self._progression_bonus(
            (reward_prev.map_bank, reward_prev.map_num),
            (new_state.map_bank, new_state.map_num),
        )

        # Build experience (caller decides whether to store or ship it)
        new_state_enc = self.policy.encode_state(new_state)
        exp = Experience(
            state_encoding=state_enc,
            task_encoding=task_enc,
            action=ACTION_TO_IDX[action],
            reward=reward,
            next_state_encoding=new_state_enc,
            done=False,
        )
        moved = (prev_state.player_x, prev_state.player_y) \
            != (new_state.player_x, new_state.player_y)
        return exp, new_state, action, reward, breakdown, fired, moved

    def _execute_pure_rl_step(self, state: GameState):
        """
        Pure RL step:
          a ~ pi_theta(.|s)
          env step
          r = unit_tests(prev,curr) (+ optional shaping)
          store exp
        """
        task = self._dummy_task()

        exp, new_state, action, reward, breakdown, fired, moved = self.env_step(
            state, task, self.epsilon
        )
        self.policy.store_experience(exp)

        self.total_steps += 1

        # Learning curve. Windowed rather than per-step: a real run is tens of
        # thousands of steps and the per-step series is mostly noise. `moved`
        # is measured against the post-battle state (see env_step), matching
        # the pre-refactor behaviour.
        self.metrics.log_step_reward(
            step=self.total_steps,
            reward=reward,
            breakdown=breakdown,
            fired=fired,
            moved=moved,
            map_name=new_state.map_name,
            loss=self._last_loss,
            epsilon=self.epsilon,
        )

        # Broadcast to WebSocket clients (throttled to reduce overhead)
        if self.server and self.total_steps % 5 == 0:
            # Send frame every 5 steps
            frame_data = self.emulator.get_screen_png()
            if frame_data:
                self.server.send_frame(frame_data)
            # Send game state
            self.server.send_state(new_state.to_dict())
            # Send RL-specific step data
            rl_data = {
                "step": self.total_steps,
                "action": action,
                "reward": reward,
                "epsilon": self.epsilon,
                "tier1": breakdown.tier1 if breakdown else 0.0,
                "tier2": breakdown.tier2 if breakdown else 0.0,
                "tier3": breakdown.tier3 if breakdown else 0.0,
                "penalties": breakdown.penalties if breakdown else 0.0,
                "fired_tests": fired,
            }
            self.server.send_rl_step(rl_data)

        # Progress indicator with reward breakdown
        if self.total_steps % 250 == 0:
            if breakdown is not None:
                print(
                    f"  [RL] step={self.total_steps} r={reward:.3f} "
                    f"tier1={breakdown.tier1:.2f} tier2={breakdown.tier2:.2f} "
                    f"tier3={breakdown.tier3:.2f} pen={breakdown.penalties:.2f}"
                )
            else:
                print(f"  [RL] step={self.total_steps} r={reward:.3f}")

    def _compute_reward(
        self,
        prev_state: GameState,
        new_state: GameState,
        task: Task,
    ) -> float:
        """Compute reward for transition."""
        reward = 0.0

        # Small negative reward for each step (encourages efficiency)
        reward -= 0.01

        # Reward for task-relevant progress
        if task.type == TaskType.NAVIGATE:
            # Could add distance-based reward here
            pass
        elif task.type == TaskType.TRAIN:
            # Reward for level ups
            prev_max_level = max((p.level for p in prev_state.party), default=0)
            new_max_level = max((p.level for p in new_state.party), default=0)
            if new_max_level > prev_max_level:
                reward += 1.0
        elif task.type == TaskType.BATTLE:
            # Reward for winning battles
            if prev_state.in_battle and not new_state.in_battle:
                reward += 0.5
            # Reward for dealing damage
            if prev_state.enemy_hp and new_state.enemy_hp:
                damage = prev_state.enemy_hp - new_state.enemy_hp
                if damage > 0:
                    reward += 0.1

        # Big reward for badges
        if new_state.badge_count > prev_state.badge_count:
            reward += 10.0

        return reward

    def _handle_battle(self, state: GameState) -> bool:
        """Deal with a wild encounter: catch it if that pays, else flee.

        Wild encounters otherwise pin the agent in place - directional input
        moves the battle cursor rather than the player, so every step scores
        the "stuck" penalty while nothing progresses. Trainer and Safari
        battles cannot be fled and are left for the policy to play out.

        The catch branch exists because auto-fleeing made Tier 3 structurally
        unreachable: those tests are almost all party_size_increased, and a
        party never grows if every encounter is fled. Rather than choose
        globally, this asks per encounter whether catching would actually pay
        - an unfired Tier 3 catch test in scope here, and a ball in the bag -
        and only then stays in.

        Returns True if it acted, meaning the caller must re-read state.
        """
        if not state.in_battle:
            return False
        # An evolution scene also reads as in_battle; fleeing would press B
        # and cancel it. The caller's own step advances it (_evolution_step).
        if getattr(self.emulator, 'evolution_scene_active', lambda: False)():
            return False

        active = battle.active_slot(state.party)
        if active is not None and getattr(self.emulator, 'resolve_move_learning', lambda slot: False)(
                self._learning_replacement):
            return True

        if (
            self.config.catch_when_rewarded
            and state.is_catchable_battle
            and self.unit_rewarder.has_pending_catch_objective(state)
        ):
            caught = self.emulator.attempt_catch(
                is_in_battle=lambda: self.state_reader.read().in_battle,
                party_size=lambda: len(self.state_reader.read().party),
                ball_count=lambda: self.state_reader.read().ball_count,
            )
            if caught:
                print("  [CATCH] Caught a Pokemon")
                return True
            # Out of balls, or it broke free every time - fall through and
            # leave rather than stand in the encounter collecting penalties.

        # TRAIN-BY-FIGHTING. A wild encounter is the only XP the agent can
        # get - trainer battles are ~5 per deep run - and fleeing every one of
        # them is why the party has never gained a level. When the Pokemon
        # that actually answers the NEXT gym is below that leader's WEAKEST
        # team member, stay in and fight instead of running.
        #
        # Returning False (rather than fighting here) hands the encounter to
        # the caller's _handle_trainer_battle via _navigate_step, which picks
        # moves by type effectiveness and STAB - the same executor that fights
        # trainers, and now protected by the forced-switch watchdog. Nothing
        # about a wild battle needs different handling once we decide not to
        # run: can_flee is only ever consulted by escape_battle.
        #
        # Gated on the COUNTER, not the whole party, on purpose: this save
        # carries a Lv4 Caterpie and a Lv4 Kakuna that would never clear any
        # threshold, so "every member is under-levelled" would train forever.
        if self._should_train_by_fighting(state):
            return False

        if self.config.auto_escape_battles and state.can_flee:
            self.emulator.escape_battle(
                is_in_battle=lambda: self.state_reader.read().in_battle,
                can_flee=lambda: self.state_reader.read().can_flee,
                party_hp=lambda: [p.current_hp for p in self.state_reader.read().party],
            )
            return True

        return False

    def _should_train_by_fighting(self, state: GameState) -> bool:
        """Train the actual counter in the lead, and flee on a recovery trip."""
        if not getattr(self.config, "train_when_underleveled", True) or not state.can_flee:
            return False
        if getattr(self, '_counter_heal_pending', False):
            return False
        lead = state.party[0] if state.party else None
        if not lead or lead.current_hp * 10 <= lead.max_hp * 7 or lead.status:
            return False
        leader = battle.next_gym_leader(state.badge_count)
        if leader is None:
            return False
        counters = set(battle.types_effective_against(battle.GYM_LEADER_TYPES[leader]))
        has_counter = any(counters.intersection(battle.species_types(p.species_id)) for p in state.party)
        if has_counter and not counters.intersection(battle.species_types(lead.species_id)):
            return False  # fighting with Mankey does not train the waiting Pikachu
        threshold = max(battle.GYM_LEADER_TEAM_LEVELS[leader]) + 2
        if leader == 'Lt. Surge':
            from .story import surge_counter
            plan = surge_counter(state)
            if plan is not None:
                threshold = plan[2]
        if leader == 'Misty' and lead.species_id == 25:
            threshold = max(threshold, 26)
        return lead.level < threshold

    def _checkpoint_satisfied(self, cp: dict, state: GameState) -> bool:
        """Whether a checkpoint's conditions all hold.

        Every declared condition must pass. The old version tested only
        badge_required and additionally required it to be > 0, which made the
        six pre-Brock checkpoints unreachable.
        """
        if state.badge_count < cp.get("badge_required", 0):
            return False
        if len(state.party) < cp.get("party_min", 0):
            return False
        wanted = cp.get("map_visited")
        if wanted and wanted not in self._visited_maps:
            return False
        return True

    def _check_checkpoint(self, state: GameState):
        """Check if we've reached a new checkpoint.

        Membership is tracked as a SET, not as a high-water id. The
        checkpoints are not ordered by difficulty from an arbitrary save: the
        shipped mid-game state satisfies 1, 3, 4 and 7 at step 0, and skipping
        every id below the high-water mark then made 2 (Viridian City), 5
        (Viridian Forest) and 6 (Pewter City) permanently unreachable. Across
        27 recorded runs all three of those maps were visited and none of the
        three checkpoints ever fired.
        """
        self._visited_maps.add(state.map_name)
        for cp in CHECKPOINTS:
            if cp["id"] in self._reached_checkpoints:
                continue
            if not self._checkpoint_satisfied(cp, state):
                continue

            self._reached_checkpoints.add(cp["id"])
            # Kept as the highest id reached, since target_checkpoint is a
            # "get at least this far" threshold rather than a set membership.
            self.current_checkpoint = max(self.current_checkpoint, cp["id"])
            print(f"\n[CHECKPOINT] Reached: {cp['name']}")

            self.metrics.log_checkpoint(
                checkpoint_id=cp["id"],
                name=cp["name"],
                tasks_attempted=len(self.metrics.task_log),
                tasks_succeeded=sum(1 for t in self.metrics.task_log if t.success),
                total_steps=self.total_steps,
                total_llm_calls=self.metrics.run_metrics.total_llm_calls,
                deaths=self.metrics.run_metrics.total_deaths,
            )

            if self.server:
                self.server.send_checkpoint(cp["id"], cp["name"])

            if self.config.save_checkpoints:
                self._save_checkpoint_state(cp["id"])
            break

    def _check_target_reached(self) -> bool:
        """Check if target checkpoint reached."""
        if self.config.target_checkpoint == 0:
            return False  # No target, run until max steps
        return self.current_checkpoint >= self.config.target_checkpoint

    def _check_death(self, state: GameState) -> bool:
        """Check if player whited out (simplified)."""
        # Could check for Pokemon Center respawn, all Pokemon fainted, etc.
        return False

    def _get_current_objective(self) -> str:
        """Lowest checkpoint not yet credited.

        Keyed off the reached set rather than the highest id, so an out-of-
        order start save does not make the objective skip past goals the
        player has genuinely not met.
        """
        for cp in CHECKPOINTS:
            if cp["id"] not in self._reached_checkpoints:
                return cp["name"]
        return "Complete the game"

    def _save_checkpoint_state(self, checkpoint_id: int):
        """Save emulator state at checkpoint."""
        path = Path(self.config.runs_dir) / f"{self.metrics.run_id}_cp{checkpoint_id}.state"
        self.emulator.save_state(path)
        print(f"  Saved state: {path}")

    def _observe_progress(self, state):
        """Observe existing state/cache only; never advance or navigate the game."""
        from .progress import next_gym_readiness
        planner = getattr(self, '_nav_planner', None)
        region = planner._region((state.map_bank, state.map_num),
                                 state.player_x, state.player_y) if planner else None
        pending = getattr(self, '_counter_heal_pending', False)
        task = getattr(self, 'current_task', None)
        gym = task is not None and normalize(task.target) in ('MISTY', 'LT SURGE')
        activity = ('battle' if state.in_battle else
                    'healing_trip' if gym and pending else
                    'training' if gym and getattr(self, '_counter_training', False) else
                    'gym_approach' if gym else 'navigation')
        self.metrics.progress.observe(
            self.total_steps, state, region,
            next_gym_readiness(state, self.config.train_when_underleveled,
                            pending, getattr(self, '_surge_losses' if state.has_cascade_badge else '_misty_losses', 0)), activity)

    def _finalize(self, success: bool):
        """Finalize the run."""
        state = self.state_reader.read()
        self._observe_progress(state)

        # Update total steps in metrics (especially important for pure RL mode)
        self.metrics.run_metrics.total_steps = self.total_steps

        self.metrics.finalize(
            success=success,
            final_badges=state.badge_count,
            final_party=[
                {"species": p.species_id, "level": p.level}
                for p in state.party
            ],
        )

        # Notify clients and stop server
        if self.server:
            self.server.update_status(is_running=False)
            self.server.stop()

        try:
            print(self.unit_rewarder.report())
        except Exception:
            pass

        # Save final policy weights
        weights_path = Path(self.config.runs_dir) / f"{self.metrics.run_id}_policy.npz"
        self.policy.save(str(weights_path))
        print(f"Saved policy weights: {weights_path}")

        # Persist the frontier planner's learned map graph, if any navigate
        # task ever created one this run - see frontier.FrontierPlanner's
        # save_cache/load_cache and _graph_cache_version.
        if self._nav_planner is not None:
            self._nav_planner.save_cache()
