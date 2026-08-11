"""
Deterministic unit-test-style reward evaluator.

Tests are pure functions of (prev_state, curr_state), making rewards
fully deterministic and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import json

from .state import GameState
from .config import UnitTestRewardsConfig
from .bundles import build_index, normalize, resolve


# location_changed_to targets come from the strategy guide, which names places
# the way a reader would, not the way the ROM does. Anchored prefix matching
# already bridges most of the gap ("MT MOON" -> "MT MOON 1F"), leaving 95 tests
# across 78 targets unreachable. They split three ways.

# 1. The guide's name for one specific map.
LOCATION_ALIASES = {
    "OAKS LABORATORY": "PALLET TOWN PROFESSOR OAKS LAB",
    "OAKS LAB": "PALLET TOWN PROFESSOR OAKS LAB",
    "RESEARCH LAB": "PALLET TOWN PROFESSOR OAKS LAB",
    "YOUR HOME": "PALLET TOWN PLAYERS HOUSE",
    "PLAYERS HOUSE INTERIOR": "PALLET TOWN PLAYERS HOUSE",
    "YOUR RIVALS HOME": "PALLET TOWN RIVALS HOUSE",
    "RIVALS HOUSE INTERIOR": "PALLET TOWN RIVALS HOUSE",
    # Bill lives in the Sea Cottage; the guide only ever calls it Bill's house.
    "BILLS HOUSE": "ROUTE 25 SEA COTTAGE",
    "BILLS HOUSE INTERIOR": "ROUTE 25 SEA COTTAGE",
    "PEWTER GYM": "PEWTER CITY GYM",
    "PEWTER GYM INTERIOR": "PEWTER CITY GYM",
    "PEWTER MUSEUM": "PEWTER CITY MUSEUM",
    "CERULEAN GYM INTERIOR": "CERULEAN CITY GYM",
    "BIKE SHOP INTERIOR": "CERULEAN CITY BIKE SHOP",
    "DAYCARE INTERIOR": "ROUTE 5 POKEMON DAY CARE",
    # The ROM spells the basement floors with a space.
    "MT MOON B1": "MT MOON B 1F",
    "MT MOON B2": "MT MOON B 2F",
    "LOWER DECK": "SSANNE B 1F CORRIDOR",
    "UNDERGROUND PATH TO ROUTE 5": "UNDERGROUND PATH NORTH ENTRANCE",
    "UNDERGROUND PATH TO ROUTE 6": "UNDERGROUND PATH SOUTH ENTRANCE",
    "UNDERGROUND PASSAGE TO ROUTE 7": "UNDERGROUND PATH WEST ENTRANCE",
    "UNDERGROUND PATH EW": "UNDERGROUND PATH EAST WEST TUNNEL",
    # The guide misspells Vermilion with two Ls throughout; bundles.py carries
    # the same alias in the opposite direction for bundle keys.
    "VERMILLION CITY": "VERMILION CITY",
    "SS ANNE": "SSANNE",
    "CAPTAINS QUARTERS": "SSANNE CAPTAINS OFFICE",
    "DINING AREA": "SSANNE KITCHEN",
    # Gyms and landmarks the guide names by leader or short form.
    "LT SURGES ELECTRIC GYM": "VERMILION CITY GYM",
    "CELADON GYM": "CELADON CITY GYM",
    "CELADON DEPARTMENT STORE": "CELADON CITY DEPARTMENT STORE",
    "CELADON GAME CORNER": "CELADON CITY GAME CORNER",
    # Red/Blue called it the Celadon Mansion; FireRed renamed it.
    "CELADON MANSION": "CELADON CITY CONDOMINIUMS",
    # The Game Corner basement IS the Rocket Hideout.
    "GAME CORNER B1": "ROCKET HIDEOUT B 1F",
    "FAN CLUB INTERIOR": "VERMILION CITY POKEMON FAN CLUB",
    "FISHING GURU INTERIOR": "ROUTE 12 FISHING HOUSE",
    "NAME RATER INTERIOR": "LAVENDER TOWN HOUSE",
    "LAVENDER TOWN POKE MART": "LAVENDER TOWN MART",
    "ROUTE 11 DIGLETTS CAVE": "DIGLETTS CAVE NORTH ENTRANCE",
    # Accent stripped by normalize() in the guide extraction, but not here.
    "POKMON TOWER 3F": "POKEMON TOWER 3F",
    "POKMON TOWER 5F": "POKEMON TOWER 5F",
    # Guide qualifiers the ROM does not carry.
    "LAVENDER TOWN AREA": "LAVENDER TOWN",
    "ROUTE 10 SOUTH": "ROUTE 10",
    "CELADON CITY AREA": "CELADON CITY",
    "CELADON CITY CONNECTION": "CELADON CITY",
    "FIGHTING DOJO INTERIOR": "SAFFRON CITY DOJO",
    "SAFFRON GYM INTERIOR": "SAFFRON CITY GYM",
    "FUCHSIA GYM INTERIOR": "FUCHSIA CITY GYM",
    "WARDENS HOUSE INTERIOR": "FUCHSIA CITY WARDENS HOUSE",
    "FISHING GURUS HOUSE": "ROUTE 12 FISHING HOUSE",
    "SECRET HOUSE": "SAFARI ZONE SECRET HOUSE",
    "CINNABAR GYM": "CINNABAR ISLAND GYM",
    "POKEMON LAB": "CINNABAR ISLAND POKEMON LAB",
    "POKMON LAB INTERIOR": "CINNABAR ISLAND POKEMON LAB",
    "POKMON HOUSE INTERIOR": "LAVENDER TOWN VOLUNTEER POKEMON HOUSE",
    # Cycling Road is Route 17.
    "CYCLING ROAD PROPER": "ROUTE 17",
    # Approximate. The guide's "Pokemon House" with floors is the Cinnabar
    # mansion, not Lavender's single-floor Volunteer House - the floor suffix
    # is the only thing distinguishing them, so this could be wrong.
    "POKEMON HOUSE 2F": "POKEMON MANSION 2F",
    "POKEMON HOUSE B1": "POKEMON MANSION B 1F",
    "ABANDONED HOUSE INTERIOR": "POKEMON MANSION",
    # Approximate. The in-game trade house is a numbered Cerulean house.
    "TRADERS HOUSE": "CERULEAN CITY HOUSE",
}

# 2. A CLASS of map, not one map. "Enter a Pokemon Center" is a real objective
#    and FireRed has 20+ of them, so no single name can express it. The value
#    is a substring that must appear in the map name.
#
#    The POK/POKMON spellings are not typos: normalize() strips the accent from
#    "POKeMON", and the guide extraction lost it in different places.
LOCATION_CLASSES = {
    "POKEMON CENTER": "POKEMON CENTER",
    "POKEMON CENTER INTERIOR": "POKEMON CENTER",
    "POKMON CENTER INTERIOR": "POKEMON CENTER",
    "POKE MART": "MART",
    "POKE MART INTERIOR": "MART",
    "POK MART INTERIOR": "MART",
    "HOUSE INTERIOR": "HOUSE",
    "GYM INTERIOR": "GYM",
    "MUSEUM INTERIOR": "MUSEUM",
    "POKEMON TOWER INTERIOR": "POKEMON TOWER",
    "INDIVIDUAL CABIN ROOMS": "SSANNE",
    "POK MART": "MART",
    "SILPH CO INTERIOR": "SILPH CO",
    "VARIOUS SILPH CO FLOORS": "SILPH CO",
    # The guide numbers the Safari Zone's areas; the ROM names them by
    # compass direction, and the numbering does not map cleanly onto it. A
    # class match at least credits reaching the Safari Zone at all.
    "AREA TWO": "SAFARI ZONE",
    "AREA THREE": "SAFARI ZONE",
    "AREA TWO UPPER": "SAFARI ZONE",
}

# 3. Not places at all - guide narration the extractor mistook for a location.
#    These can never match and should not be counted as coverage gaps.
LOCATION_NOT_A_PLACE = {
    "BLOCKED BY THIRSTY GUARDS",
    # Terrain descriptions and multi-route spans, not map names. "ROUTES 1718"
    # is the extractor running "Routes 17/18" together; it names two maps, so
    # no single target can express it.
    "WATER AREAS",
    "ROUTES 1718",
}


@dataclass
class RewardBreakdown:
    """Breakdown of reward by tier for logging and analysis."""
    total: float = 0.0
    tier1: float = 0.0
    tier2: float = 0.0
    tier3: float = 0.0
    penalties: float = 0.0


class UnitTestRewarder:
    """Evaluates deterministic unit-test-style rewards."""

    def __init__(self, cfg: UnitTestRewardsConfig):
        self.cfg = cfg
        self.bundles = self._load_bundles(cfg.bundles_path) if cfg.enabled else {}
        # Track "once" tests per episode/run
        self.fired_once: set[str] = set()
        # For optional decay
        self.last_fired_step: dict[str, int] = {}
        self.step_idx: int = 0
        # location name -> bundle key, built lazily from the loaded bundles
        self._index: dict[str, str] | None = None
        # test types present in the bundles that this evaluator cannot score
        self.unsupported_types: set[str] = set()
        # locations visited this episode, for new_location tests
        self._seen_locations: set[str] = set()
        # consecutive steps without the player's coordinates changing
        self._stuck_counter: int = 0
        # stall penalties already charged for the current stall; cleared
        # the moment the player moves, so each stall is charged once
        self._stall_fired: set[str] = set()
        # whether the current all-fainted episode has already been charged;
        # cleared as soon as any party member has HP again
        self._whiteout_charged: bool = False
        # resolved-bundle-merged-with-default, cached per location key
        self._merged: dict[str, dict] = {}
        # Progress milestones are measured against the run's starting
        # state, not just the previous step. With a mid-game save the
        # agent begins with badges and a full party, so strict curr > prev
        # deltas can only fire on a NEW badge - everything the save had
        # already achieved is permanently unrewardable.
        self._start_badges: int | None = None
        self._max_party: int = 0
        self._max_badges: int = 0
        self._max_total_level: int = 0

    def audit(self, start_map: str | None = None) -> str:
        """Summarise what is actually scoreable, for printing at startup.

        A 100k-step run once scored Tier 3 = 0.00 because only 1 of 44 Tier 3
        tests was ever in scope. That is cheap to detect before the run rather
        than after, so surface it up front.
        """
        if self._index is None:
            self._index = build_index(self.bundles.keys())

        lines = []
        by_tier = {1: 0, 2: 0, 3: 0}
        for name, bundle in self.bundles.items():
            if name.startswith("_") or not isinstance(bundle, dict):
                continue
            for t in bundle.get("tests", []):
                by_tier[int(t.get("tier", 1))] = by_tier.get(int(t.get("tier", 1)), 0) + 1
        lines.append(
            f"  bundles={len(self.bundles)}  tests: "
            f"tier1={by_tier.get(1, 0)} tier2={by_tier.get(2, 0)} tier3={by_tier.get(3, 0)}"
        )

        if start_map:
            key = resolve(start_map, self._index)
            if not key:
                lines.append(f"  start map {start_map!r} resolves to: (default only)")
            else:
                local = self.bundles.get(key, {})
                fallback = self.bundles.get("_default", self.bundles.get("default", {}))
                counts = {1: 0, 2: 0, 3: 0}
                for t in list(local.get("tests", [])) + list(fallback.get("tests", [])):
                    tier = int(t.get("tier", 1))
                    counts[tier] = counts.get(tier, 0) + 1
                lines.append(
                    f"  start map {start_map!r} -> bundle {key!r}: "
                    f"tier1={counts.get(1, 0)} tier2={counts.get(2, 0)} tier3={counts.get(3, 0)}"
                )
                if counts.get(3, 0) == 0:
                    lines.append("  WARNING: no Tier 3 tests in scope at the start map")
        return "\n".join(lines)

    def report(self) -> str:
        """End-of-run summary of what fired and what could not be scored."""
        lines = []
        if self.unsupported_types:
            lines.append(f"  unsupported test types seen: {sorted(self.unsupported_types)}")
        lines.append(f"  distinct tests fired: {len(self.last_fired_step)}")
        return "\n".join(lines)

    def reset_episode(self):
        """Reset episode-level state (once constraints, decay tracking)."""
        self.fired_once.clear()
        self.last_fired_step.clear()
        self.step_idx = 0
        self._seen_locations.clear()
        self._stuck_counter = 0
        self._stall_fired.clear()
        self._whiteout_charged = False
        # The high-water marks MUST reset too. Leaving them set would make
        # party_size_increased and badge_count_increased permanently
        # unfireable in every episode after the first, since they compare
        # against max(prev, self._max_*). _start_badges gates the
        # re-initialisation of the other two, so it has to clear as well.
        self._start_badges = None
        self._max_party = 0
        self._max_badges = 0
        self._max_total_level = 0
        self._merged.clear()
        self.unsupported_types.clear()

    def _load_bundles(self, path: str) -> dict:
        """Load test bundles from JSON file."""
        p = Path(path)
        # If relative, try resolving from lab directory
        if not p.is_absolute() and not p.exists():
            lab_dir = Path(__file__).parent.parent
            p = lab_dir / path
        if not p.exists():
            # If bundles do not exist yet, return empty default
            return {"default": {"tests": [], "penalties": []}}
        with open(p) as f:
            data = json.load(f)
        # The generated file wraps the bundles: {"_meta": ..., "bundles": {...}}.
        # Returning it unwrapped left self.bundles with two keys ("_meta",
        # "bundles"), so nothing ever resolved and every test scored zero.
        return data.get("bundles", data) if isinstance(data, dict) else data

    def _get_bundle(self, prev: GameState, curr: GameState) -> dict:
        """Get appropriate test bundle for current state.

        Previously this looked up str(map_id) - a number - against a file keyed
        by location names, so it never matched and every step silently fell back
        to the generic "default" bundle. The guide-derived tests were never
        being evaluated at all.
        """
        if self._index is None:
            self._index = build_index(self.bundles.keys())

        # The generated file names its fallback "_default"; older/hand-written
        # ones use "default". Accept either.
        empty = {"tests": [], "penalties": []}
        fallback = self.bundles.get("_default", self.bundles.get("default", empty))

        key = resolve(curr.map_name, self._index)
        if not (key and key in self.bundles):
            return fallback

        # Merge the location's bundle WITH the default, rather than replacing
        # it. The universal milestones - caught a Pokemon, earned a badge,
        # evolved - live only in _default, so returning the resolved bundle
        # alone meant they were never evaluated anywhere. Measured effect: of
        # 44 Tier 3 tests, exactly one was ever in scope across a 100k-step
        # run, and Tier 3 scored 0.00 throughout.
        cached = self._merged.get(key)
        if cached is None:
            local = self.bundles[key]
            local_ids = {t.get("id") for t in local.get("tests", [])}
            local_pen = {t.get("id") for t in local.get("penalties", [])}
            cached = dict(local)
            cached["tests"] = list(local.get("tests", [])) + [
                t for t in fallback.get("tests", []) if t.get("id") not in local_ids
            ]
            cached["penalties"] = list(local.get("penalties", [])) + [
                t for t in fallback.get("penalties", []) if t.get("id") not in local_pen
            ]
            self._merged[key] = cached
        return cached

    def reward(
        self, prev: GameState, curr: GameState
    ) -> Tuple[float, RewardBreakdown, List[str]]:
        """
        Compute reward for state transition.

        Returns:
            total_reward: The total reward value
            breakdown: RewardBreakdown with tier-level details
            fired: List of test IDs that fired
        """
        self.step_idx += 1
        bundle = self._get_bundle(prev, curr)

        # Track immobility once per step, not per test - several tests may
        # consult coords_same and incrementing inside _eval_test would
        # multiply-count a single stationary step.
        if (prev.player_x, prev.player_y) == (curr.player_x, curr.player_y):
            self._stuck_counter += 1
        else:
            self._stuck_counter = 0
            self._stall_fired.clear()

        breakdown = RewardBreakdown()
        fired: List[str] = []

        # Evaluate positive tests
        for t in bundle.get("tests", []):
            if not self._enabled_for_tier(t.get("tier", 1)):
                continue
            if self._should_skip_once(t):
                continue
            if self._eval_test(t, prev, curr):
                r = self._apply_weights(t)
                r = self._apply_decay(t, r)
                breakdown.total += r
                self._accumulate_tier(breakdown, t.get("tier", 1), r)
                fired.append(t.get("id", "unknown"))
                self._mark_fired(t)

        # Evaluate penalties
        if self.cfg.enable_penalties:
            for t in bundle.get("penalties", []):
                if self._should_skip_once(t):
                    continue
                if self._eval_test(t, prev, curr):
                    r = float(t.get("reward", 0.0)) * self.cfg.penalty_weight
                    r = self._apply_decay(t, r)
                    breakdown.total += r
                    breakdown.penalties += r
                    fired.append(t.get("id", "unknown"))
                    self._mark_fired(t)

        # Update high-water marks AFTER evaluation, so the tests above compare
        # against the state before this step's progress.
        if self._start_badges is None:
            self._start_badges = prev.badge_count
            self._max_badges = prev.badge_count
            self._max_party = len(prev.party)
            self._max_total_level = self._total_level(prev)
        self._max_badges = max(self._max_badges, curr.badge_count)
        self._max_party = max(self._max_party, len(curr.party))
        self._max_total_level = max(self._max_total_level, self._total_level(curr))

        # Record after evaluation so new_location sees the pre-arrival set.
        self._seen_locations.add(prev.map_name)
        self._seen_locations.add(curr.map_name)

        return breakdown.total, breakdown, fired

    def _enabled_for_tier(self, tier: int) -> bool:
        """Check if tier is enabled in config."""
        if tier == 1:
            return self.cfg.enable_tier1
        if tier == 2:
            return self.cfg.enable_tier2
        if tier == 3:
            return self.cfg.enable_tier3
        return True

    def _accumulate_tier(self, b: RewardBreakdown, tier: int, r: float):
        """Add reward to appropriate tier bucket."""
        if tier == 1:
            b.tier1 += r
        elif tier == 2:
            b.tier2 += r
        elif tier == 3:
            b.tier3 += r

    def _apply_weights(self, t: dict) -> float:
        """Apply tier weights to base reward."""
        base = float(t.get("reward", 0.0))
        tier = int(t.get("tier", 1))
        if tier == 1:
            return base * self.cfg.tier1_weight
        if tier == 2:
            return base * self.cfg.tier2_weight
        if tier == 3:
            return base * self.cfg.tier3_weight
        return base

    def _apply_decay(self, t: dict, r: float) -> float:
        """Apply optional decay for repeated rewards."""
        decay = float(self.cfg.reward_decay)
        if decay <= 0:
            return r
        tid = str(t.get("id", ""))
        last = self.last_fired_step.get(tid)
        if last is None:
            return r
        # Decay magnitude with time since last fired
        dt = max(self.step_idx - last, 1)
        return r * (decay ** (1 / dt))

    def _mark_fired(self, t: dict):
        """Mark test as fired for once constraints and decay tracking."""
        tid = str(t.get("id", ""))
        if tid:
            self.last_fired_step[tid] = self.step_idx
        if self.cfg.use_once_constraints and t.get("once", False) and tid:
            self.fired_once.add(tid)

    def has_pending_catch_objective(self, state: GameState) -> bool:
        """Whether an unfired catch reward is in scope where the player stands.

        Tier 3 is almost entirely party_size_increased ("catch a Pokemon"),
        and auto_escape_battles makes those structurally unreachable - fleeing
        every wild encounter means the party never grows. Rather than choose
        globally between fleeing and catching, the harness asks this per
        encounter and only stays in the battle when catching would actually
        pay.

        Deliberately narrow: Tier 3 only, party_size_increased only, and not
        already fired. A broad reading would keep the agent in every battle it
        ever meets, which is the behaviour auto-escape exists to prevent.
        """
        if not self.cfg.enabled or not self.cfg.enable_tier3:
            return False
        bundle = self._get_bundle(state, state)
        for t in bundle.get("tests", []):
            if int(t.get("tier", 1)) != 3:
                continue
            if t.get("type") != "party_size_increased":
                continue
            if self._should_skip_once(t):
                continue
            return True
        return False

    def _should_skip_once(self, t: dict) -> bool:
        """Check if test should be skipped due to once constraint."""
        if not self.cfg.use_once_constraints:
            return False
        if not t.get("once", False):
            return False
        tid = str(t.get("id", ""))
        return tid in self.fired_once

    def _eval_test(self, t: dict, prev: GameState, curr: GameState) -> bool:
        """Evaluate a single test condition."""
        ttype = t.get("type")

        # Coordinate tests are measured on one specific map, but bundles are
        # shared by every map resolving to them (a shop inside a town uses the
        # town's bundle). Without this guard, matching coordinates in an
        # unrelated interior would satisfy a landmark test.
        scoped_to = t.get("map_name")
        if scoped_to and curr.map_name != scoped_to:
            return False

        if ttype == "coords_changed":
            return (prev.player_x != curr.player_x) or (prev.player_y != curr.player_y)

        if ttype == "coords_same":
            # Fires ONCE per stall, when immobility first crosses the
            # threshold - not on every step thereafter.
            #
            # Firing continuously makes a dead-end cost -0.5 per step for as
            # long as the agent is in it, which is unbounded. Measured over
            # 100k steps: penalties totalled -27,590 against +802 of positive
            # reward, movement collapsed from 81 to 0.9 per window, and 30% of
            # windows had zero movement. The policy correctly learned that
            # standing still in a cheap spot beats exploring.
            #
            # As a discrete "you are stuck, do something else" signal it stays
            # informative, while step_cost keeps a small continuous pressure
            # against idling.
            threshold = int(t.get("threshold", 30))
            if self._stuck_counter < threshold:
                return False
            tid = str(t.get("id", "stuck"))
            if tid in self._stall_fired:
                return False
            self._stall_fired.add(tid)
            return True

        if ttype == "coord_delta":
            axis = t.get("axis")
            direction = t.get("direction")
            if axis == "x":
                dx = curr.player_x - prev.player_x
                return dx > 0 if direction == "positive" else dx < 0
            if axis == "y":
                dy = curr.player_y - prev.player_y
                return dy > 0 if direction == "positive" else dy < 0
            return False

        if ttype == "coord_in_region":
            # Fires on ENTERING the region, not on standing in it.
            #
            # This is a raw predicate on curr, so its only repeat-suppression
            # was `once: true` in the data plus use_once_constraints - and
            # that is an exposed config knob. With it off, the 137
            # coord_in_region tests pay +2.0 per step for as long as the agent
            # stands inside a rewarded box, against +0.1 for a move and -0.01
            # step cost: a 20:1 incentive to stand still, an order of
            # magnitude worse than the coords_same stall bug. "Reach this
            # region" is an event, so score the transition.
            def _inside(s: GameState) -> bool:
                return (
                    int(t.get("minX", -999)) <= s.player_x <= int(t.get("maxX", 999))
                    and int(t.get("minY", -999)) <= s.player_y <= int(t.get("maxY", 999))
                )

            scoped = t.get("map_name")
            if scoped and prev.map_name != curr.map_name:
                # Arrived on the scoped map this step; entering counts.
                return _inside(curr)
            return _inside(curr) and not _inside(prev)

        if ttype == "map_changed":
            return prev.map_id != curr.map_id

        if ttype == "map_is":
            return curr.map_id == int(t.get("target", -1))

        # Progress milestones compare against the best seen so far this run,
        # not just the previous step. A strict curr > prev delta fires only on
        # the exact transition step; if the agent loses a party member and
        # re-catches one, or the reader blips, the milestone is gone forever.
        # High-water marks make these robust and idempotent.
        if ttype == "badge_count_increased":
            return curr.badge_count > max(prev.badge_count, self._max_badges)

        if ttype == "party_size_increased":
            return len(curr.party) > max(len(prev.party), self._max_party)

        if ttype == "battle_started":
            return (not prev.in_battle) and curr.in_battle

        if ttype == "battle_ended":
            return prev.in_battle and (not curr.in_battle)

        # --- types present in the guide bundles that were previously unhandled ---
        # Without these, 200+ of the 675 extracted tests silently scored 0,
        # including every location_changed_to (the largest Tier 2 group).

        if ttype == "always":
            return True

        if ttype == "location_changed":
            return prev.map_name != curr.map_name

        if ttype == "location_changed_to":
            target = normalize(str(t.get("target", "")))
            if not target or target in LOCATION_NOT_A_PLACE:
                return False
            curr_name = normalize(curr.map_name)
            if normalize(prev.map_name) == curr_name:
                return False

            # A class target ("POKEMON CENTER INTERIOR") is satisfied by any
            # map of that kind, so it matches on substring rather than prefix.
            klass = LOCATION_CLASSES.get(target)
            if klass:
                return klass in curr_name

            target = LOCATION_ALIASES.get(target, target)
            # Anchored like bundle resolution: "MT MOON 1F" satisfies "MT MOON",
            # but "ROUTE 22" must not satisfy "ROUTE 2".
            return curr_name == target or curr_name.startswith(target + " ")

        if ttype == "new_location":
            if prev.map_name == curr.map_name:
                return False
            return curr.map_name not in self._seen_locations

        if ttype == "level_increased":
            # High-water mark, like party_size_increased and
            # badge_count_increased. A bare curr > prev scores any RECOVERY
            # as a gain: if a party slot reads short for one frame (personality
            # reading 0 while the slot is written), the total dips and the
            # rebound pays +5, repeatably. This is once:False, so nothing else
            # would stop it.
            total = self._total_level(curr)
            if total <= max(self._total_level(prev), self._max_total_level):
                return False
            return True

        if ttype == "pokemon_evolved":
            # Compare species as a MULTISET, not slot-by-slot, so a party
            # reorder is not an evolution. Sending a Pokemon out can move it
            # between slots, which escape_battle/send_out_healthy cause
            # constantly.
            #
            # This is the only Tier 3 test with once=False - the single
            # repeatable reward in the game - and the agent learned to farm
            # it: Tier 3 income per quarter rose 40 -> 100 -> 220 -> 480 while
            # movement fell, and at hidden_dim=256 it reached 1980 in Q3 with
            # movement collapsed to 46 per window.
            #
            # Tracing the firings showed the dominant cause was NOT reordering
            # but torn species reads on battle-start frames (see
            # StateReader._read_species); this check alone left ~40 per quarter
            # still firing. Both fixes are needed, and only together do the
            # phantom evolutions reach zero.
            #
            # Residual known gap: swapping a Pokemon at a PC also changes the
            # multiset and still scores. Distinguishing that needs an evolution
            # table, which is not worth carrying yet.
            if len(prev.party) != len(curr.party):
                return False
            return (sorted(p.species_id for p in prev.party)
                    != sorted(p.species_id for p in curr.party))

        if ttype == "battle_won":
            # A trainer battle that ended without a whiteout. The game exposes
            # no explicit win flag we have located, so this is an
            # approximation - but restricting it to TRAINER battles matters:
            # wild battles are auto-fled, and "fled" is not "won". Without the
            # restriction, running away from any wild encounter in greater
            # Pewter City would have paid out the 15-point "defeat Brock" test.
            if not (prev.in_battle and prev.is_trainer_battle):
                return False
            if curr.in_battle:
                return False
            return not self._all_fainted(curr)

        if ttype == "all_fainted":
            # Edge-triggered, latched until the party recovers.
            #
            # A whiteout is an EVENT worth -50 once; being fainted is a STATE
            # that persists for many steps. The test is once=False (a run can
            # legitimately white out more than once), so returning the raw
            # condition charged -50 on EVERY step until the party healed - and
            # the player cannot move during the whiteout sequence, so nothing
            # cleared it quickly. Measured: 2 of 15 seeds lost a single
            # 250-step window to this, at -3452 and -2702, which was enough to
            # drag the mean of the whole experiment negative.
            fainted = self._all_fainted(curr)
            if not fainted:
                self._whiteout_charged = False
                return False
            if self._whiteout_charged:
                return False
            self._whiteout_charged = True
            return True

        if ttype == "dialog_changed":
            # FireRed dialog text has not been located in memory; scoring this
            # as False is preferable to guessing at a buffer.
            self.unsupported_types.add(ttype)
            return False

        self.unsupported_types.add(str(ttype))
        return False

    @staticmethod
    def _total_level(s: GameState) -> int:
        return sum(p.level for p in s.party)

    @staticmethod
    def _all_fainted(s: GameState) -> bool:
        # .all() on an empty party would be vacuously true
        return bool(s.party) and all(p.current_hp == 0 for p in s.party)
