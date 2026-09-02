"""LLM interface for strategic planning."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import json

from .state import GameState, MAP_NAMES
from .tasks import Task
from .bundles import build_index, resolve
from .battle import GYM_LEADER_TYPES, types_effective_against


@dataclass
class LLMConfig:
    model: str = "llama3.2:3b"
    temperature: float = 0.7
    max_tokens: int = 256
    timeout: float = 300.0
    base_url: str = "http://localhost:11434"  # Ollama default
    # Sampling seed. None = let the server pick (i.e. unseeded, the old
    # behaviour). This existing gap made multi-seed measurement unreadable:
    # `ExperimentConfig.seed` reaches Python's/numpy's RNG but never got here,
    # so two runs of the "SAME" seed could and did diverge. Measured
    # 2026-08-19: seed 1000 ran byte-identically - Route 1 (26), Viridian City
    # (65), Route 22 (46), Route 2 (89), Forest (59) - and then chose a
    # different task on an IDENTICAL prompt, turning one measurement into an
    # apparent regression that was pure sampling noise. Harness sets this from
    # the experiment seed so a run is reproducible end to end.
    seed: Optional[int] = None


@dataclass
class TaskHistory:
    task: Task
    success: bool
    steps: int
    failure_reason: str = ""


class LLMBackend(ABC):
    """Abstract base class for LLM backends."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate response from prompt."""
        pass


class OllamaBackend(LLMBackend):
    """Ollama backend for local LLMs."""

    def __init__(self, config: LLMConfig):
        self.config = config
        try:
            import httpx
            self.client = httpx.Client(timeout=getattr(config, 'timeout', 300.0))
        except ImportError:
            raise ImportError("httpx not installed. Run: pip install httpx")

    def generate(self, prompt: str) -> str:
        options = {
            "temperature": self.config.temperature,
            "num_predict": self.config.max_tokens,
        }
        # Only send `seed` when set: omitting it preserves Ollama's own
        # default (unseeded), so this cannot change behaviour for callers
        # that never configure one.
        if self.config.seed is not None:
            options["seed"] = self.config.seed
        response = self.client.post(
            f"{self.config.base_url}/api/generate",
            json={
                "model": self.config.model,
                "prompt": prompt,
                "stream": False,
                "options": options,
            },
        )
        response.raise_for_status()
        return response.json()["response"]


class OpenAIBackend(LLMBackend):
    """OpenAI-compatible API backend (works with OpenAI, Groq, Together, etc.)."""

    def __init__(self, config: LLMConfig, api_key: str = ""):
        self.config = config
        self.api_key = api_key
        try:
            import httpx
            self.client = httpx.Client(timeout=getattr(config, 'timeout', 300.0))
        except ImportError:
            raise ImportError("httpx not installed. Run: pip install httpx")

    def generate(self, prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response = self.client.post(
            f"{self.config.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.config.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


class LlamaCppBackend(LLMBackend):
    """llama.cpp server backend (e.g., from Threadfork).

    The llama-server provides an OpenAI-compatible API.
    Default endpoint: http://localhost:8080

    To use with Threadfork's bundled server:
        /Applications/threadfork.app/Contents/MacOS/llama-server \
            -m "/path/to/model.gguf" \
            --port 8080
    """

    THREADFORK_SERVER = "/Applications/threadfork.app/Contents/MacOS/llama-server"
    THREADFORK_MODELS = "/Users/sid/Library/Application Support/ai.threadfork.app/models"

    def __init__(self, config: LLMConfig, model_path: str = ""):
        self.config = config
        self.model_path = model_path
        self.server_process = None
        try:
            import httpx
            self.client = httpx.Client(timeout=120.0)
        except ImportError:
            raise ImportError("httpx not installed. Run: pip install httpx")

    def generate(self, prompt: str) -> str:
        response = self.client.post(
            f"{self.config.base_url}/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            json={
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def start_server(self, model_path: str = None, port: int = 8080):
        """Start the llama-server with specified model."""
        import subprocess
        import os

        model = model_path or self.model_path
        if not model:
            # Default to Threadfork's Qwen model
            model = os.path.join(self.THREADFORK_MODELS, "Qwen3-4B-Q4_K_M.gguf")

        if not os.path.exists(model):
            raise FileNotFoundError(f"Model not found: {model}")

        if not os.path.exists(self.THREADFORK_SERVER):
            raise FileNotFoundError(f"llama-server not found: {self.THREADFORK_SERVER}")

        self.server_process = subprocess.Popen(
            [self.THREADFORK_SERVER, "-m", model, "--port", str(port), "-c", "4096"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # Update config URL
        self.config.base_url = f"http://localhost:{port}"
        print(f"Started llama-server on port {port} with model: {os.path.basename(model)}")

        # Wait a moment for server to start
        import time
        time.sleep(3)

    def stop_server(self):
        """Stop the llama-server if we started it."""
        if self.server_process:
            self.server_process.terminate()
            self.server_process = None


SYSTEM_PROMPT = """You are playing Pokemon FireRed. Your goal is to complete the game efficiently.

You will receive the current game state and must issue ONE task at a time.

Available task types:
- navigate: Go to a location (e.g., "navigate | Oak's Lab")
- catch: Catch a Pokemon (e.g., "catch | Pikachu")
- train: Train party to a level (e.g., "train | level 14")
- battle: Fight a trainer/gym (e.g., "battle | Brock")
- buy: Purchase items (e.g., "buy | 5 Potions")
- use_item: Use an item (e.g., "use_item | Potion on Pikachu")
- talk: Talk to an NPC (e.g., "talk | Professor Oak")

IMPORTANT EARLY GAME SEQUENCE:
1. If you have NO Pokemon, you MUST go to Oak's Lab in Pallet Town and talk to Professor Oak to get your starter
2. After getting starter, deliver Oak's Parcel from Viridian City Mart
3. Then you can proceed to train and battle gyms

Respond with ONLY the task in this format:
TASK: type | target | brief reason
The target must be a bare name only - no brackets, no status notes.

Example:
TASK: navigate | Oak's Lab | Need to get starter Pokemon from Professor Oak"""


# Location naming comes from GameState.map_name, which resolves FireRed's
# (bank, number) pair against the verified 425-entry table. The old hand-written
# dict here used Pokemon Red's flat map ids (0 = Pallet Town), which FireRed
# does not use - it reports bank << 8 | number, so Pallet Town is 768.


def _load_guide() -> dict:
    """FireRed progression guide: map name -> objectives and next location.

    Generated by tools/gen_firered_guide.py from the structure of a FR/LG
    walkthrough. Absent or malformed, the planner falls back to its built-in
    early-game hints, so this is never fatal.
    """
    path = Path(__file__).resolve().parent.parent / "data" / "firered_guide.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["locations"]
    except (OSError, KeyError, ValueError):
        return {}


GUIDE = _load_guide()
# The guide is keyed by outdoor locations, but the player spends much of the
# game inside buildings whose names extend them ("ROUTE 2 VIRIDIAN FOREST
# NORTH ENTRANCE"). Reuse the bundle resolver so interiors inherit the guidance
# for the place they belong to, instead of falling through to no hint at all.
_GUIDE_INDEX = build_index(GUIDE.keys()) if GUIDE else {}

# Every real map name, for validating a target before the prompt hands it to
# the planner as a literal string to use (see Planner._next_hop's gym case).
_MAP_NAME_SET = set(MAP_NAMES.values())


class Planner:
    """LLM-based strategic planner."""

    def __init__(
        self,
        backend: LLMBackend,
        strategy_guide: Optional[dict] = None,
    ):
        self.backend = backend
        self.strategy_guide = strategy_guide or {}
        self.task_history: list[TaskHistory] = []

    def get_next_task(
        self,
        state: GameState,
        objective: str,
        failure_context: Optional[str] = None,
        map_knowledge: Optional[str] = None,
    ) -> str:
        """Query LLM for next task."""
        prompt = self._build_prompt(state, objective, failure_context, map_knowledge)
        return self.backend.generate(prompt)

    def record_task_result(
        self,
        task: Task,
        success: bool,
        steps: int,
        failure_reason: str = "",
    ):
        """Record task outcome for history."""
        self.task_history.append(
            TaskHistory(
                task=task,
                success=success,
                steps=steps,
                failure_reason=failure_reason,
            )
        )
        # Keep last 10 tasks
        if len(self.task_history) > 10:
            self.task_history = self.task_history[-10:]

    def _build_prompt(
        self,
        state: GameState,
        objective: str,
        failure_context: Optional[str] = None,
        map_knowledge: Optional[str] = None,
    ) -> str:
        """Build prompt with game state and context.

        `map_knowledge` is a short digest of map connections the frontier
        planner has actually confirmed by crossing them, this run or a prior
        one (FrontierPlanner.graph_digest). Found live: after a navigate task
        failed, the LLM kept re-suggesting the same target repeatedly, with
        no visibility into what the planner had already explored. Reports
        plain facts (map -> map), not a "dead end"/"good route" verdict - see
        graph_digest's own docstring for why that judgment call was tried and
        deliberately dropped. Kept short (the digest itself caps how much it
        returns) - this project's LLM backend was measured with a specific,
        tight prompt shape (3/3 well-formed TASK lines against the real
        prompt), and a large addition risks degrading that without
        re-measuring it.
        """
        parts = [SYSTEM_PROMPT, ""]

        # Current objective
        parts.append(f"CURRENT OBJECTIVE: {objective}")
        parts.append("")

        # Game state
        parts.append("GAME STATE:")
        parts.append(f"- Location: {state.map_name} ({state.player_x}, {state.player_y})")
        parts.append(f"- Party: {state.party_summary()}")
        parts.append(f"- Badges: {state.badge_count}/8")
        parts.append(f"- Money: ${state.money}")
        if state.in_battle:
            parts.append(f"- IN BATTLE (Enemy HP: {state.enemy_hp})")
        parts.append("")

        # Recent task history
        if self.task_history:
            parts.append("RECENT TASKS:")
            for h in self.task_history[-5:]:
                status = "OK" if h.success else "FAILED"
                parts.append(f"- {h.task.to_prompt()} [{status}, {h.steps} steps]")
                if h.failure_reason:
                    parts.append(f"  Reason: {h.failure_reason}")
            parts.append("")

        # What the frontier planner already knows about the map graph -
        # see the map_knowledge docstring above.
        if map_knowledge:
            parts.append(f"MAP KNOWLEDGE: {map_knowledge}")
            parts.append("")

        # Failure context (if re-planning)
        if failure_context:
            parts.append(f"FAILURE CONTEXT: {failure_context}")
            parts.append("")

        # Strategy hint (if available)
        hint = self._get_strategy_hint(state, objective)
        if hint:
            parts.append(f"STRATEGY HINT: {hint}")
            parts.append("")

        # The single most expensive mistake this planner makes, measured: at
        # one decision - having just reached Viridian Forest - it names a
        # BACKWARD target (Viridian City) instead of the forward one, and the
        # run is effectively over. Baseline `8b50b45`: 3 of 4 seeds lost that
        # way.
        #
        # Note the guide hint ALREADY said "Here: Continue to PEWTER CITY." -
        # the information was present and the model did not act on it. It had
        # to infer "the target field should be the next hop" and instead
        # reached for a place it recognised. So this does not add information;
        # it removes an inference, by handing over the exact string to put in
        # the target field, placed LAST so it is the final thing read.
        #
        # Phrased as a strong default rather than a prohibition: backtracking
        # is sometimes genuinely right (healing, buying balls - the save
        # carries only 2), so the model keeps the ability to override when the
        # objective calls for it.
        nxt = self._next_hop(state)
        if nxt:
            parts.append(f"NEXT TARGET: {nxt}")
            parts.append(
                f'Use exactly "{nxt}" as the target unless the objective '
                f"clearly needs something else. Do not pick a place you have "
                f"already left."
            )
            parts.append("")

        parts.append("What is the next task?")

        return "\n".join(parts)

    @staticmethod
    def _pending_leader(entry: dict, badge_count: int) -> Optional[str]:
        """The Gym Leader standing between the player and their NEXT badge at
        this guide location, or None.

        Kanto's gyms are strictly ordered, and the guide's `battles` list names
        whichever leader lives on this map regardless of when they are actually
        reachable - Viridian Gym (Giovanni, badge 8) sits right on the route
        out of Pallet Town. Surfacing that unconditionally once told a badge-0
        LLM to go win "badge #1" from Giovanni and seeded the false
        Route-22-leads-to-Pewter belief (fixed in 80d4b72). So the leader only
        counts when their position in the ladder IS the badge the player is
        about to earn.

        Shared by the strategy hint and the NEXT TARGET line specifically so
        the two can never disagree about whether a gym is pending here - they
        did, and the disagreement is what this helper exists to prevent.
        """
        for b in (entry.get("battles") or []):
            if b.startswith("Gym Leader "):
                who = b[len("Gym Leader "):]
            elif b.startswith("Leader "):
                who = b[len("Leader "):]
            else:
                continue
            order = list(GYM_LEADER_TYPES)
            if who in order and order.index(who) == badge_count:
                return who
        return None

    def _next_hop(self, state: GameState) -> Optional[str]:
        """The guide's `next` location for wherever the player is standing.

        Same resolution the strategy hint uses (so building interiors inherit
        their parent location's route), and None when the guide has nothing to
        say - in which case the prompt gains no NEXT TARGET line at all rather
        than a misleading one.

        EXCEPTION - a pending gym leader outranks the route. Measured
        2026-09-02: standing in Cerulean City (and even INSIDE Cerulean City
        Gym) with the objective "Defeat Misty (Cascade Badge)", the model
        emitted `navigate | Route 24` in 10 of 10 samples. The prompt was not
        missing the information - the strategy hint said "A Gym Leader battle
        is here: Gym Leader Misty (Water-type) - win the badge before
        continuing" - but the NEXT TARGET line is imperative, concrete, and
        deliberately LAST, and the guide's `next` for Cerulean is ROUTE 24
        (the walkthrough sends you to Bill and back before Misty). Its "unless
        the objective clearly needs something else" escape hatch was never
        taken in any sample.

        So when a leader is pending here, point the line AT the gym instead of
        past it. All eight gym maps resolve as navigate targets, so this hands
        over a string the planner can actually path to, which is the whole
        reason the NEXT TARGET line exists (see _build_prompt).
        """
        guide_key = resolve(state.map_name, _GUIDE_INDEX) if _GUIDE_INDEX else None
        entry = GUIDE.get(guide_key) if guide_key else None
        if not entry:
            return None
        if self._pending_leader(entry, state.badge_count):
            gym = f"{guide_key} GYM"
            # Only if it is a real map name - never invent a target the
            # planner will fail to resolve and then burn a replan on.
            if gym in _MAP_NAME_SET:
                return gym
        nxt = entry.get("next")
        return nxt if nxt and nxt != guide_key else None

    def _get_strategy_hint(self, state: GameState, objective: str) -> str:
        """Get relevant hint from the FireRed progression guide.

        Falls back to the hardcoded early-game hints when the current map is
        not in the guide (building interiors, mostly).

        Keyed on resolved map names rather than raw ids. The previous version
        compared against Pokemon Red's flat map ids (0 = Pallet Town, 40 =
        Oak's Lab), none of which occur in FireRed's bank<<8|number scheme, so
        every branch was dead.
        """
        where = state.map_name

        guide_key = resolve(where, _GUIDE_INDEX) if _GUIDE_INDEX else None
        entry = GUIDE.get(guide_key) if guide_key else None
        if entry:
            parts = []
            if guide_key != where:
                parts.append(f"You are inside {where}, part of {guide_key}.")
            objectives = entry.get("objectives") or []
            if objectives:
                parts.append("Here: " + "; ".join(objectives) + ".")
            # Gym leaders are the real progression gates (a badge unlocks the
            # next HM/area), but the DERIVED objectives name them only
            # inconsistently - Brock made it into Pewter's objective, yet
            # Lt. Surge (Vermilion) and Erika (Celadon) live only in the
            # structural `battles` list and never reached the planner. Surface
            # any Leader from that list when the objectives have not already, so
            # the LLM knows to stop and win the badge before moving on. These are
            # names already in the guide file (no walkthrough prose is added -
            # see the guide _meta), and they pair with the battle executor.
            obj_text = " ".join(objectives)
            # Badge-order gating now lives in _pending_leader, shared with
            # _next_hop so the hint and the NEXT TARGET line cannot disagree
            # about whether a gym is pending here. They did: the hint said
            # "win the badge before continuing" while NEXT TARGET pointed at
            # ROUTE 24, and the model followed NEXT TARGET 10 times out of 10.
            for b in (entry.get("battles") or []):
                if not (b.startswith("Leader") or b.startswith("Gym Leader")):
                    continue
                if b.startswith("Gym Leader "):
                    who = b[len("Gym Leader "):]
                else:
                    who = b[len("Leader "):]
                # Kanto's gyms are strictly ordered (Brock..Giovanni) and the
                # guide's `battles` list names whichever leader lives in THIS
                # map regardless of when they're actually reachable - e.g.
                # Viridian Gym (Giovanni, badge 8) sits right on the route
                # north out of Pallet Town. Surfacing it unconditionally told
                # the LLM to detour to "Giovanni's Gym for badge #1" at badge
                # 0, seeding a false Route-22-leads-to-Pewter belief that
                # later stalled a whole task budget. Only hint the leader who
                # is actually next.
                if who != self._pending_leader(entry, state.badge_count):
                    continue
                if who not in obj_text:
                    hint = (
                        f"A Gym Leader battle is here: {b} - win the badge "
                        f"before continuing."
                    )
                    # Surface the leader's team TYPE too (independent public
                    # game data, same category as the guide's own leader
                    # names - see GYM_LEADER_TYPES) so the LLM can reason
                    # about matchups BEFORE walking into the gym, not just
                    # react turn-by-turn once battle.choose_move_index takes
                    # over.
                    leader_type = GYM_LEADER_TYPES.get(who)
                    if leader_type:
                        counters = types_effective_against(leader_type)
                        hint = (
                            f"A Gym Leader battle is here: {b} "
                            f"({leader_type.capitalize()}-type) - win the "
                            f"badge before continuing."
                        )
                        if counters:
                            counters_str = "/".join(
                                c.capitalize() for c in counters
                            )
                            hint += (
                                f" Consider {counters_str}-type moves or "
                                f"counters."
                            )
                    parts.append(hint)
            nxt = entry.get("next")
            # The last objective is already "Continue to <next>"; only add the
            # route line when it would say something new.
            already_said = any(str(nxt) in o for o in objectives) if nxt else True
            if nxt and nxt != guide_key and not already_said:
                parts.append(f"The route continues to {nxt}.")
            if parts:
                return " ".join(parts)

        # Early game hints
        if len(state.party) == 0:
            if where.startswith("PALLET TOWN PLAYERS HOUSE"):
                return "You're in your house. Go downstairs and head south to Oak's Lab to get your starter Pokemon."
            elif where == "PALLET TOWN":
                return "You're in Pallet Town. Oak's Lab is the large building at the south of town. Go there to get your starter."
            elif "PROFESSOR OAKS LAB" in where:
                return "You're in Oak's Lab! Talk to Professor Oak and choose a starter Pokemon from the Pokeballs on the table."
            else:
                return "You have no Pokemon! You must return to Pallet Town and visit Oak's Lab to get your starter."

        # After getting starter
        if state.badge_count == 0 and len(state.party) > 0:
            if "PROFESSOR OAKS LAB" in where:
                return "Now head north through Route 1 to Viridian City to get Oak's Parcel from the Mart."
            elif where in ("PALLET TOWN", "ROUTE 1"):
                return "Head north to Viridian City. The Mart there has Oak's Parcel."
            elif where.startswith("VIRIDIAN CITY"):
                return "Get Oak's Parcel from the Mart, then return it to Oak. After that, head to Pewter City for the first gym."

        return ""
