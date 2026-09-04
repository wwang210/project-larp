"""Experiment configuration."""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Literal
import json


@dataclass
class EmulatorConfig:
    rom_path: str = "pokemon_red.gb"
    headless: bool = True
    speed: int = 0  # 0 = uncapped
    save_state_path: Optional[str] = None  # Start from a raw core-state dump
    # Start from the .sav next to the ROM via the title screen's CONTINUE,
    # instead of a raw state dump - for a save produced by playing manually
    # in a standalone mGBA session (see Emulator.continue_from_title). Takes
    # priority over save_state_path if both are set, since a real save file
    # existing implies that's what's actually meant to be used.
    continue_from_save: bool = False
    frame_skip: int = 4  # Frames per action (pure RL loop)
    action_hold_frames: int = 8
    action_release_frames: int = 4


@dataclass
class LLMConfig:
    backend: str = "ollama"  # "ollama" | "openai" | "llamacpp"
    model: str = "llama3.2:3b"
    base_url: str = "http://localhost:11434"
    api_key: str = ""  # For OpenAI-compatible APIs
    model_path: str = ""  # For llama.cpp: path to .gguf file
    temperature: float = 0.7
    max_tokens: int = 256
    enabled: bool = True  # Ignored in pure_rl mode
    # Seconds to wait for a completion. The planner is called roughly once per
    # task (up to 1000 steps), so a slow model costs little - but a large one
    # partially offloaded to system RAM can take minutes on its first call,
    # well past the 60s the client used to hard-code.
    timeout: float = 300.0


@dataclass
class PolicyConfig:
    state_dim: int = 64
    task_dim: int = 32
    hidden_dim: int = 128
    learning_rate: float = 1e-3
    epsilon_start: float = 0.3
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    train_every: int = 100  # Train every N steps
    batch_size: int = 32
    # Centre and rescale the advantage by the sampled batch's mean/std.
    #
    # MEASURED HARMFUL - leave off. The reasoning for it is sound (rewards
    # span roughly -1 to +15 and the update is linear in the advantage, so one
    # milestone outweighs hundreds of steps), but it lost in three independent
    # experiments, most recently 0 of 3 seeds positive with movement
    # collapsing mid-run (1320->192, 817->160, 3046->577). Flattening the
    # milestone signal appears to remove the thing the reward design depends
    # on. Kept as an option only so the result stays reproducible.
    normalize_advantage: bool = False
    # Learn a state-value baseline V(s) and train the policy on the advantage
    # (return - V(s)) instead of the raw return. This is the principled version
    # of what normalize_advantage tried to do with a batch-global mean: a
    # STATE-DEPENDENT baseline cuts policy-gradient variance without flattening
    # the milestone signal the way batch centring did (measured harmful). A
    # small value head shares the hidden trunk; value_coef weights its
    # regression loss into the shared update. Off by default so it stays a
    # measurable A/B against plain REINFORCE, exactly like normalize_advantage.
    use_value_baseline: bool = False
    value_coef: float = 0.5
    # Feed a local walkability patch (from VMap collision bits) into the state
    # vector's unused tail slots, so the policy can finally SEE walls around it
    # instead of navigating blind on (x, y) alone. Off by default -> the tail
    # slots stay zero and encode_state is unchanged, so it is a clean A/B.
    use_collision_grid: bool = False
    # Feed a local "have I been here this run" patch into the state vector so
    # the policy can tell explored ground from unexplored and stop re-treading -
    # feature-based memory, no RNN. Needs state_dim large enough for the patch
    # (128). Off by default for a clean A/B. Pairs with novelty_reward, which
    # supplies the incentive to seek new tiles.
    use_visited_grid: bool = False
    # Feed a bearing (dx, dy) toward the next objective's map into the state, so
    # the policy has a sense of WHICH WAY to head, not just where it's been. The
    # harness builds a map-connectivity graph from the game's own connection
    # data and BFSes toward the next unreached checkpoint's map. Off by default.
    use_goal_bearing: bool = False
    # Credit an action with the discounted return over the next n_step
    # experiences rather than its immediate reward. n_step=1 reproduces the
    # original immediate-reward behaviour exactly.
    gamma: float = 0.99
    n_step: int = 1
    load_weights: Optional[str] = None  # Path to pre-trained weights
    ignore_task: bool = False  # Pure-RL mode: ignore task conditioning
    # Mask START/SELECT out of action selection. Both open menus that block
    # movement until dismissed and serve no purpose in navigation training.
    exclude_menu_actions: bool = True


@dataclass
class TaskConfig:
    default_budget: int = 1000  # Max steps per task
    replan_on_failure: bool = True
    max_replans: int = 3
    enabled: bool = True  # Ignored in pure_rl mode


@dataclass
class UnitTestRewardsConfig:
    """Configuration for deterministic unit-test-style rewards."""
    enabled: bool = True
    bundles_path: str = "data/test-bundles.json"
    enable_tier1: bool = True
    enable_tier2: bool = True
    enable_tier3: bool = True
    enable_penalties: bool = True
    tier1_weight: float = 1.0
    tier2_weight: float = 1.0
    tier3_weight: float = 1.0
    penalty_weight: float = 1.0
    use_once_constraints: bool = True
    reward_decay: float = 0.0


@dataclass
class ExperimentConfig:
    name: str = "default"
    description: str = ""

    # Execution mode
    agent_mode: Literal["hierarchical_llm", "pure_rl"] = "hierarchical_llm"
    reward_mode: Literal["shaping", "unit_tests", "mixed"] = "shaping"
    seed: int = 42

    # Target checkpoint (0 = as far as possible)
    target_checkpoint: int = 0
    max_steps: int = 100000

    # Exploration bonus added when the agent steps onto a tile it has not
    # visited this run - the proven Pokemon-RL "seek new coordinates" signal,
    # and the incentive half of feature-based memory (use_visited_grid is the
    # perception half). 0.0 = off. A generic bonus, deliberately OUTSIDE the
    # compiled-guide reward thesis, so it is opt-in and kept small.
    novelty_reward: float = 0.0

    # Bonus paid ONCE each time the agent reaches a new FURTHEST progression map
    # (a CHECKPOINTS entry with a map_visited condition). Unlike novelty_reward,
    # which pays for any unvisited tile and so can be farmed by local wandering,
    # this pays only for forward map progress, so it rewards getting THROUGH the
    # game rather than exploring one area thoroughly. 0.0 = off. Kept larger than
    # novelty_reward so reaching a new area dominates farming the current one.
    # Pairs with use_goal_bearing (the perception half: a bearing to the target).
    progression_reward: float = 0.0

    # Auto-flee wild battles. Directional input in a battle drives the menu,
    # not the player, so an unattended agent otherwise sits in encounters
    # collecting stuck penalties. Trainer/Safari battles are never auto-fled.
    auto_escape_battles: bool = True

    # Stay in a wild battle and throw balls when an unfired Tier 3 catch test
    # is in scope and the bag has one. Tier 3 is almost entirely
    # party_size_increased, so auto_escape_battles alone made it structurally
    # unreachable - a party never grows if every encounter is fled. Narrowly
    # gated so the agent does not simply stop fleeing everything.
    catch_when_rewarded: bool = True
    # Fight wild encounters instead of fleeing while the party's answer to the
    # NEXT gym leader is below that leader's weakest team member. See
    # Harness._should_train_by_fighting. Wild battles are the only XP source a
    # run has (trainer battles are ~5 per deep run), and fleeing all of them is
    # why the party has never gained a level.
    # DEFAULT OFF. The decision logic is correct and tested; turning this on
    # produces a hang that is REAL but NOT YET EXPLAINED.
    #
    # Observed twice (2026-09-02): with this on, the agent enters a wild battle
    # on Route 1 and never leaves - `in_battle` stays True for 400 and 600
    # steps across two runs, every later navigate leg fails, party and enemy HP
    # both frozen, stale-flag watchdog silent (there IS a live enemy, so it is
    # correctly not firing).
    #
    # What it is NOT: "the wild-battle fight path is broken". Checked directly
    # afterwards - a wild encounter driven only through _navigate_step resolved
    # in ONE call (Mankey attacked, the Rattata fainted). fight_with_move
    # handles wild battles fine.
    #
    # The difference between the working and hanging cases is that the hang
    # goes through _handle_battle FIRST, whose leading branch is attempt_catch.
    #
    # The obvious suspect - "in_battle pins TRUE after a successful catch" -
    # is DISPROVED (2026-09-03). Forced a guaranteed catch by writing a Master
    # Ball into the bag: on capture, in_battle goes False immediately and
    # enemy_party comes back EMPTY, and stays that way over 480 idle frames.
    #
    # That also kills the evidence it rested on. The hung state showed a
    # RATTATA in the party AND a RATTATA at 15/15 in enemy_party, which looked
    # like one caught Pokemon stuck in the enemy slot - but a real catch empties
    # enemy_party, so those were two different Rattata and the match was
    # coincidence. The hang is a genuine LIVE wild battle that does not
    # progress; why fight_with_move lands no attack there, while working in
    # isolation, is still open.
    train_when_underleveled: bool = False

    # Watch/stream frame rate for --server mode ONLY, as BROWSER frames per
    # second. 0 keeps the historical behaviour (uncapped, one frame per 6th
    # step - jumpy and sped up). A positive value streams the frames that
    # occur DURING each action - the actual walking animation - paced to real
    # time, so the browser shows smooth 1x gameplay instead of teleporting a
    # tile per action. 30 is smooth; the emulator is ~60fps native so this is
    # capped there. No effect without a server, so training is never slowed.
    watch_fps: int = 0

    # Playback speed multiplier for watch mode, independent of watch_fps.
    # 1.0 = real time, 1.5 = 1.5x faster. Smoothness (frame rate) is unchanged;
    # only the real-time pacing budget per emitted frame is scaled.
    watch_speed: float = 1.0

    # Component configs
    emulator: EmulatorConfig = field(default_factory=EmulatorConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    unit_tests: UnitTestRewardsConfig = field(default_factory=UnitTestRewardsConfig)

    # Output
    runs_dir: str = "runs"
    save_checkpoints: bool = True
    checkpoint_interval: int = 1  # Save state every N checkpoints

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ExperimentConfig":
        """Create from dictionary.

        Keys beginning with "__" are treated as comments and dropped. JSON has
        no comment syntax, and these configs carry decisions worth recording
        next to the value they explain. Unknown keys without the prefix still
        raise, so genuine typos are not silently swallowed.
        """
        def strip_notes(d: dict) -> dict:
            return {k: v for k, v in (d or {}).items() if not k.startswith("__")}

        data = strip_notes(data)
        return cls(
            name=data.get("name", "default"),
            description=data.get("description", ""),
            agent_mode=data.get("agent_mode", "hierarchical_llm"),
            reward_mode=data.get("reward_mode", "shaping"),
            seed=data.get("seed", 42),
            target_checkpoint=data.get("target_checkpoint", 0),
            max_steps=data.get("max_steps", 100000),
            # These two were declared on the dataclass but never read here, so
            # every config that set them was silently ignored and the defaults
            # applied regardless. Every FireRed config in the repo sets
            # auto_escape_battles explicitly.
            auto_escape_battles=data.get("auto_escape_battles", True),
            catch_when_rewarded=data.get("catch_when_rewarded", True),
            train_when_underleveled=data.get("train_when_underleveled", False),
            novelty_reward=data.get("novelty_reward", 0.0),
            progression_reward=data.get("progression_reward", 0.0),
            watch_fps=data.get("watch_fps", 0),
            watch_speed=data.get("watch_speed", 1.0),
            emulator=EmulatorConfig(**strip_notes(data.get("emulator", {}))),
            llm=LLMConfig(**strip_notes(data.get("llm", {}))),
            policy=PolicyConfig(**strip_notes(data.get("policy", {}))),
            task=TaskConfig(**strip_notes(data.get("task", {}))),
            unit_tests=UnitTestRewardsConfig(**strip_notes(data.get("unit_tests", {}))),
            runs_dir=data.get("runs_dir", "runs"),
            save_checkpoints=data.get("save_checkpoints", True),
            checkpoint_interval=data.get("checkpoint_interval", 1),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "ExperimentConfig":
        """Load config from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls.from_dict(data)

    def save(self, path: str | Path):
        """Save config to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# Progression checkpoints.
#
# Each carries the condition that actually proves it. Previously every
# checkpoint was matched on badge_required alone, and _check_checkpoint only
# fired when badge_required > 0 - so the six pre-Brock checkpoints could never
# trigger no matter what the agent did.
#
#   badge_required : badges the player must hold
#   party_min      : party size the player must have
#   map_visited    : map name (as StateReader reports it) that must be reached
CHECKPOINTS = [
    {"id": 1, "name": "Get starter Pokemon", "badge_required": 0, "party_min": 1},
    {"id": 2, "name": "Reach Viridian City", "badge_required": 0, "map_visited": "VIRIDIAN CITY"},
    {"id": 3, "name": "Reach Route 2", "badge_required": 0, "map_visited": "ROUTE 2"},
    {"id": 4, "name": "Build a party of 2", "badge_required": 0, "party_min": 2},
    {"id": 5, "name": "Reach Viridian Forest", "badge_required": 0, "map_visited": "VIRIDIAN FOREST"},
    {"id": 6, "name": "Reach Pewter City", "badge_required": 0, "map_visited": "PEWTER CITY"},
    {"id": 7, "name": "Defeat Brock (Boulder Badge)", "badge_required": 1},
    {"id": 8, "name": "Reach Route 3", "badge_required": 1, "map_visited": "ROUTE 3"},
    {"id": 9, "name": "Reach Mt. Moon", "badge_required": 1, "map_visited": "MT MOON 1F"},
    {"id": 10, "name": "Reach Cerulean City", "badge_required": 1, "map_visited": "CERULEAN CITY"},
    {"id": 11, "name": "Defeat Misty (Cascade Badge)", "badge_required": 2},
    {"id": 12, "name": "Reach Vermilion City", "badge_required": 2, "map_visited": "VERMILION CITY"},
    {"id": 13, "name": "Defeat Lt. Surge (Thunder Badge)", "badge_required": 3},
    # ... more checkpoints for full game
]


# The story's map order, start to finish - the HONEST progress measure for a
# run, and deliberately NOT the same thing as reward or as a checkpoint count.
#
# Why this exists as its own thing, twice-measured:
#   * The CHECKPOINTS ladder above is NOT monotonic in progress. Several
#     entries are satisfied by save-state facts rather than by anything the
#     agent did - booting the natural fixture credits "Defeat Brock" at step 2
#     purely because that save already holds a badge - so counting checkpoints
#     overstates a run and, worse, credits every run equally.
#   * REWARD actively misranks play. Measured 2026-08-18 on the same stack:
#     the run that reached Pewter City and Route 3 scored 147, while an
#     earlier run that never left the Viridian area scored 513. The reward is
#     ~85% tier-1 movement tests (coord_delta / coords_changed), which are
#     maximised by wandering a small area, and its real-milestone tier (t3:
#     badges, battles, catches) scored an IDENTICAL 30.00 in both. Reward has
#     no notion of forward progress at all.
# So: judge a run by how far along this list it actually got.
# ROUTE 4 sits between ROUTE 3 and MT MOON 1F, verified from RAM rather than
# from memory (scripts/_route3_adjacency_probe.py): Route 3 declares exactly
# two connections - north to ROUTE 4, west to PEWTER CITY - and NO warps, so
# Mt. Moon is not enterable from Route 3 at all; you reach it from Route 4.
# The guide agrees. It was omitted here at first (inherited from
# measure_progress's older FORWARD_ROUTE, which skips it), and that made this
# metric UNDER-report a real run that had reached the Route 4 Pokemon Center.
STORY_ROUTE = [
    "PALLET TOWN", "ROUTE 1", "VIRIDIAN CITY", "ROUTE 2", "VIRIDIAN FOREST",
    "PEWTER CITY", "ROUTE 3", "ROUTE 4", "MT MOON 1F", "CERULEAN CITY",
    "VERMILION CITY",
]


def story_depth(map_names):
    """(index, name) of the furthest STORY_ROUTE map in `map_names`, else
    (-1, None). `map_names` is any iterable of names as StateReader reports
    them. Furthest-reached, not count: revisiting an early map cannot lower
    it, and touring side-buildings cannot raise it."""
    seen = set(map_names)
    best = (-1, None)
    for i, name in enumerate(STORY_ROUTE):
        if name in seen:
            best = (i, name)
    return best
