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

    def reset_episode(self):
        """Reset episode-level state (once constraints, decay tracking)."""
        self.fired_once.clear()
        self.last_fired_step.clear()
        self.step_idx = 0
        self._seen_locations.clear()
        self._stuck_counter = 0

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

        key = resolve(curr.map_name, self._index)
        if key and key in self.bundles:
            return self.bundles[key]
        # The generated file names its fallback "_default"; older/hand-written
        # ones use "default". Accept either.
        empty = {"tests": [], "penalties": []}
        return self.bundles.get("_default", self.bundles.get("default", empty))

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
            # Sustained immobility, not a single stationary step. The bundles
            # specify {"type": "coords_same", "threshold": 30} and the browser
            # evaluator honours it with a counter; this side ignored the field
            # and fired every stationary step. Since a normal agent is
            # stationary most of the time - turning, walking into walls, in
            # menus - that made the -0.5 penalty dominate the entire signal.
            return self._stuck_counter >= int(t.get("threshold", 30))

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
            x, y = curr.player_x, curr.player_y
            return (
                int(t.get("minX", -999)) <= x <= int(t.get("maxX", 999))
                and int(t.get("minY", -999)) <= y <= int(t.get("maxY", 999))
            )

        if ttype == "map_changed":
            return prev.map_id != curr.map_id

        if ttype == "map_is":
            return curr.map_id == int(t.get("target", -1))

        if ttype == "badge_count_increased":
            return curr.badge_count > prev.badge_count

        if ttype == "party_size_increased":
            return len(curr.party) > len(prev.party)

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
            if not target:
                return False
            curr_name = normalize(curr.map_name)
            # Anchored like bundle resolution: "MT MOON 1F" satisfies "MT MOON",
            # but "ROUTE 22" must not satisfy "ROUTE 2".
            reached = curr_name == target or curr_name.startswith(target + " ")
            return reached and normalize(prev.map_name) != curr_name

        if ttype == "new_location":
            if prev.map_name == curr.map_name:
                return False
            return curr.map_name not in self._seen_locations

        if ttype == "level_increased":
            return self._total_level(curr) > self._total_level(prev)

        if ttype == "pokemon_evolved":
            prev_species = [p.species_id for p in prev.party]
            curr_species = [p.species_id for p in curr.party]
            if len(prev_species) != len(curr_species):
                return False
            return any(a != b for a, b in zip(prev_species, curr_species))

        if ttype == "battle_won":
            # Approximated as "a battle ended without a whiteout" - the game
            # exposes no explicit outcome flag we have located.
            if not (prev.in_battle and not curr.in_battle):
                return False
            return not self._all_fainted(curr)

        if ttype == "all_fainted":
            return self._all_fainted(curr)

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
