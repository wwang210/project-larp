"""Task definitions and completion triggers."""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Callable
from .state import GameState, MAP_NAMES
from .bundles import normalize
# config imports nothing from tasks, so this is cycle-free.
from .config import CHECKPOINTS


class TaskType(Enum):
    NAVIGATE = "navigate"
    CATCH = "catch"
    TRAIN = "train"
    BATTLE = "battle"
    BUY = "buy"
    USE_ITEM = "use_item"
    # Advertised by the planner's system prompt. Without it here, any
    # "TASK: talk | ..." the model emits fails to parse and burns a replan.
    TALK = "talk"


class TaskStatus(Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Task:
    type: TaskType
    target: str  # e.g., "Pewter City", "Pikachu", "level 14"
    reason: str = ""
    budget: int = 1000  # Max steps before considered stuck
    steps_taken: int = 0
    status: TaskStatus = TaskStatus.PENDING
    # Inventory/money at the moment this task was first evaluated. buy and
    # use_item are only meaningful as a change over time, and the checker sees
    # one state at a time, so the baseline rides along with the task.
    baseline_items: Optional[dict] = None
    baseline_money: Optional[int] = None

    def to_prompt(self) -> str:
        """Format task for policy network or logging."""
        return f"{self.type.value}: {self.target}"


# Map ID reference for Pokemon Red
# Partial list - add more as needed
# Gen 3 species indices match the National Pokedex for #1-251, unlike Gen 1's
# internal ordering (where Charmander was 0xB0 rather than 4). Listing the
# Kanto dex in order gives the correct FireRed ids for free.
KANTO_SPECIES = (
    "bulbasaur", "ivysaur", "venusaur", "charmander", "charmeleon", "charizard",
    "squirtle", "wartortle", "blastoise", "caterpie", "metapod", "butterfree",
    "weedle", "kakuna", "beedrill", "pidgey", "pidgeotto", "pidgeot",
    "rattata", "raticate", "spearow", "fearow", "ekans", "arbok",
    "pikachu", "raichu", "sandshrew", "sandslash", "nidoran_f", "nidorina",
    "nidoqueen", "nidoran_m", "nidorino", "nidoking", "clefairy", "clefable",
    "vulpix", "ninetales", "jigglypuff", "wigglytuff", "zubat", "golbat",
    "oddish", "gloom", "vileplume", "paras", "parasect", "venonat",
    "venomoth", "diglett", "dugtrio", "meowth", "persian", "psyduck",
    "golduck", "mankey", "primeape", "growlithe", "arcanine", "poliwag",
    "poliwhirl", "poliwrath", "abra", "kadabra", "alakazam", "machop",
    "machoke", "machamp", "bellsprout", "weepinbell", "victreebel", "tentacool",
    "tentacruel", "geodude", "graveler", "golem", "ponyta", "rapidash",
    "slowpoke", "slowbro", "magnemite", "magneton", "farfetchd", "doduo",
    "dodrio", "seel", "dewgong", "grimer", "muk", "shellder",
    "cloyster", "gastly", "haunter", "gengar", "onix", "drowzee",
    "hypno", "krabby", "kingler", "voltorb", "electrode", "exeggcute",
    "exeggutor", "cubone", "marowak", "hitmonlee", "hitmonchan", "lickitung",
    "koffing", "weezing", "rhyhorn", "rhydon", "chansey", "tangela",
    "kangaskhan", "horsea", "seadra", "goldeen", "seaking", "staryu",
    "starmie", "mr_mime", "scyther", "jynx", "electabuzz", "magmar",
    "pinsir", "tauros", "magikarp", "gyarados", "lapras", "ditto",
    "eevee", "vaporeon", "jolteon", "flareon", "porygon", "omanyte",
    "omastar", "kabuto", "kabutops", "aerodactyl", "snorlax", "articuno",
    "zapdos", "moltres", "dratini", "dragonair", "dragonite", "mewtwo", "mew",
)
SPECIES_BY_NAME = {name: i + 1 for i, name in enumerate(KANTO_SPECIES)}
SPECIES_BY_ID = {i + 1: name.upper() for i, name in enumerate(KANTO_SPECIES)}

# Kanto gym leaders in badge-bit order, matching how StateReader assembles
# the badge bitfield from consecutive event flags.
GYM_LEADERS = (
    ("brock", "boulder"),
    ("misty", "cascade"),
    ("surge", "thunder"),
    ("erika", "rainbow"),
    ("koga", "soul"),
    ("sabrina", "marsh"),
    ("blaine", "volcano"),
    ("giovanni", "earth"),
)


class TaskChecker:
    """Checks if tasks are completed based on game state."""

    def __init__(self):
        # Location names -> FireRed map_id (bank << 8 | number), derived from
        # the verified map table rather than a hand-maintained list, so every
        # one of the 425 maps is addressable by an LLM-issued navigate task.
        #
        # Keyed by `normalize` (uppercase, strip punctuation, collapse
        # whitespace) rather than a bare .lower(), because the LLM writes
        # ordinary English and the table does not. Measured live: the model
        # asked for "Mt. Moon 1F" - echoing the checkpoint's OWN name, "Reach
        # Mt. Moon" - while the table holds "MT MOON 1F". The period alone
        # made the lookup miss, and a missed lookup is silent: the navigate
        # task falls back to the RL policy (measured no better than random)
        # and burns its whole budget. That cost 3 of 4 seeds their run at
        # Mt. Moon, looking exactly like a navigation wall.
        #
        # Verified no-op for correctness: all 425 names normalize to distinct
        # keys, so this only ever ADDS spellings that used to miss. It also
        # covers the same class for apostrophes ("Oak's Lab" -> "OAKS LAB").
        self.location_map = {
            normalize(name): (bank << 8) | num
            for (bank, num), name in MAP_NAMES.items()
        }

        # Make the names we SHOW the LLM resolvable. Checkpoints are rendered
        # into its prompt as objectives ("Reach Mt. Moon"), and it naturally
        # echoes them back as targets - but "MT MOON" is not a map. The real
        # maps are MT MOON 1F / B 1F / B 2F, so `navigate: Mt. Moon` resolved
        # to nothing and burned a full 600-step budget on the RL fallback,
        # measured live on seed 1000 immediately after it had reached Route 4.
        #
        # The checkpoint already carries the answer in its own `map_visited`,
        # so this is an exact mapping, not a guess. Deliberately NOT prefix
        # matching, which looks tempting and is unsafe here: "ROUTE 2" is a
        # prefix of ROUTE 22, ROUTE 24 and ROUTE 25.
        #
        # Existing map names always win - an alias is only added where the
        # table has no entry, so this can never redirect a real name.
        for cp in CHECKPOINTS:
            mv = cp.get("map_visited")
            if not mv:
                continue
            target_id = self.location_map.get(normalize(mv))
            if target_id is None:
                continue
            alias = re.sub(r"^\s*reach\s+", "", cp["name"], flags=re.I)
            key = normalize(alias)
            if key and key not in self.location_map:
                self.location_map[key] = target_id

        # Pokemon names -> Gen 3 species id (= National Dex for Kanto).
        self.species_map = dict(SPECIES_BY_NAME)
        self.species_map["nidoran"] = SPECIES_BY_NAME["nidoran_m"]  # default male
        self.species_map["mr. mime"] = SPECIES_BY_NAME["mr_mime"]
        self.species_map["farfetch'd"] = SPECIES_BY_NAME["farfetchd"]

    def is_completed(self, task: Task, state: GameState) -> bool:
        """Check if task is completed given current state."""
        checkers = {
            TaskType.NAVIGATE: self._check_navigate,
            TaskType.CATCH: self._check_catch,
            TaskType.TRAIN: self._check_train,
            TaskType.BATTLE: self._check_battle,
            TaskType.BUY: self._check_buy,
            TaskType.USE_ITEM: self._check_use_item,
            TaskType.TALK: self._check_talk,
        }
        checker = checkers.get(task.type)
        if checker:
            return checker(task, state)
        return False

    def _check_navigate(self, task: Task, state: GameState) -> bool:
        """Check if player reached target location.

        Normalized the same way location_map is built, so "can we path there"
        (Harness._resolve_task_map) and "did we arrive" agree on exactly which
        spellings resolve - they are documented to share this table precisely
        so they cannot disagree."""
        target_map_id = self.location_map.get(normalize(task.target))
        if target_map_id is None:
            return False
        return state.map_id == target_map_id

    def _check_catch(self, task: Task, state: GameState) -> bool:
        """Check if target Pokemon is in party."""
        target = task.target.lower()
        target_species = self.species_map.get(target)
        if target_species is None:
            return False
        return any(p.species_id == target_species for p in state.party)

    def _check_train(self, task: Task, state: GameState) -> bool:
        """Check if any Pokemon reached target level."""
        # Parse "level X" from target
        target = task.target.lower()
        try:
            if "level" in target:
                level = int(target.split("level")[-1].strip())
            else:
                level = int(target)
            return any(p.level >= level for p in state.party)
        except ValueError:
            return False

    def _check_battle(self, task: Task, state: GameState) -> bool:
        """Check if a gym leader was defeated, via their badge bit.

        Previously only Brock and Misty were handled; the other six gyms
        always reported incomplete, so those tasks could only ever end by
        exhausting their step budget.
        """
        target = task.target.lower()
        for bit, (leader, badge) in enumerate(GYM_LEADERS):
            if leader in target or badge in target:
                return bool(state.badges & (1 << bit))
        # Non-gym trainers leave no durable flag we can read, so completion
        # falls back to the task's step budget.
        return False

    def _snapshot(self, task: Task, state: GameState) -> None:
        if task.baseline_items is None:
            task.baseline_items = dict(state.items)
            task.baseline_money = state.money

    def _check_buy(self, task: Task, state: GameState) -> bool:
        """Purchased something: an item count went up and money went down.

        Deliberately item-agnostic. FireRed item ids are not verified here, and
        matching on a guessed name table would silently mis-fire; a paid-for
        inventory increase is checkable with what we do trust.
        """
        self._snapshot(task, state)
        base = task.baseline_items or {}
        gained = any(
            state.items.get(k, 0) > base.get(k, 0)
            for k in set(state.items) | set(base)
        )
        return gained and state.money < (task.baseline_money or 0)

    def _check_use_item(self, task: Task, state: GameState) -> bool:
        """Used something: an item count went down without money changing.

        The money guard distinguishes using an item from selling it.
        """
        if normalize(task.target) == 'HM01 CUT':
            return any(any(move == 15 for move, _ in p.moves) for p in state.party)
        self._snapshot(task, state)
        base = task.baseline_items or {}
        consumed = any(
            state.items.get(k, 0) < base.get(k, 0)
            for k in set(state.items) | set(base)
        )
        return consumed and state.money <= (task.baseline_money or 0)

    def _check_talk(self, task: Task, state: GameState) -> bool:
        """Verify supported story interactions through their durable outcome."""
        if normalize(task.target) == 'BILL':
            return state.story_flags.get('ss_ticket', False)
        if normalize(task.target) == 'SS ANNE CAPTAIN':
            return state.story_flags.get('hm_cut', False)
        if normalize(task.target) == 'CERULEAN ROCKET':
            return state.story_flags.get('recovered_dig', False)
        if normalize(task.target) == 'NURSE':
            from .battle import needs_healing
            return bool(state.party) and not needs_healing(state.party)
        return False


def _strip_trailing_annotation(target: str) -> str:
    """Drop a bracketed annotation the model tacked onto the target itself
    instead of using the (separately-parsed) reason field.

    Found live: without a third "|", the model sometimes appends its own
    status/commentary right after the target on the same line - e.g.
    "Route 3 [OK, 10 steps]" (echoing this project's own RECENT TASKS log
    format from the prompt) or "Viridian City [Need to reach Pewter City]".
    No real target (a map, Pokemon, or item name) ever legitimately contains
    "[...]", so this is unambiguous: the whole navigate task otherwise fails
    every downstream map-name lookup and silently falls back to the (far
    weaker) RL policy for its entire budget instead of the planner - the
    live guide-bridge stack lost two 150-step tasks to exactly this before
    it was caught.

    Generalised after a SECOND shape appeared live - a whole ITINERARY,
    echoing this project's own RECENT TASKS log format straight back at us:

        "Viridian Forest [OK, 59 steps] -> Route 24 [OK, 19 steps] -> Pewter City"

    Here the brackets are INTERIOR, so the original trailing-only strip left
    the entire string as the target and the task was lost the same silent
    way. So: strip brackets anywhere, then take the LAST arrow segment -
    that is the destination the model is working toward, while the earlier
    segments are waypoints it has usually already passed (in the measured
    case the first segment was the very map it was standing on). Safe for the
    same reason: no real target contains "[" or "->".
    """
    cleaned = re.sub(r"\s*\[[^\]]*\]\s*", " ", target)
    if "->" in cleaned:
        cleaned = cleaned.split("->")[-1]
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_task(response: str) -> Optional[Task]:
    """Parse LLM response into Task object.

    Expected format: TASK: type | target | reason
    """
    try:
        if "TASK:" not in response.upper():
            return None

        # Find the task line
        for line in response.split("\n"):
            if "TASK:" in line.upper():
                parts = line.split(":", 1)[1].strip().split("|")
                if len(parts) >= 2:
                    task_type_str = parts[0].strip().lower()
                    target = _strip_trailing_annotation(parts[1].strip())
                    reason = parts[2].strip() if len(parts) > 2 else ""

                    task_type = TaskType(task_type_str)
                    return Task(type=task_type, target=target, reason=reason)
    except (ValueError, IndexError):
        pass
    return None
