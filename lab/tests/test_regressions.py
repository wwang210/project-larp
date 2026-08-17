"""Regression tests for defects found by measuring against a live FireRed ROM.

Every test here corresponds to a bug that shipped and was scored as a real
result before being caught. None of them need an emulator or a ROM - they are
pure logic over GameState - so they run anywhere:

    pip install pytest && pytest lab/tests

Or in the lab image, which has no pytest:

    docker run --rm -v "<LAB>:/app" -w /app tesserack-lab:gba \
      python tests/test_regressions.py

See docs/FIRERED.md for the context behind each.
"""

import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tesserack.config import UnitTestRewardsConfig, CHECKPOINTS
from tesserack.harness import Harness
from tesserack.policy import Experience, PolicyNetwork
from tesserack.state import GameState, Pokemon, MAP_NAMES
from tesserack.tasks import Task, TaskType, TaskChecker
from tesserack.unit_tests import (
    LOCATION_ALIASES,
    LOCATION_CLASSES,
    LOCATION_NOT_A_PLACE,
    UnitTestRewarder,
)
from tesserack.bundles import normalize

BUNDLES = str(Path(__file__).resolve().parent.parent / "data" / "test-bundles.json")


def _cfg():
    return UnitTestRewardsConfig(bundles_path=BUNDLES)


def _state(x=10, y=10, party=None, bank=3, num=0, badges=1):
    return GameState(
        map_id=(bank << 8) | num, player_x=x, player_y=y,
        map_bank=bank, map_num=num,
        party=party if party is not None else [Pokemon(4, 13, 30, 30)],
        badges=badges,
    )


# --------------------------------------------------------------------------
# policy.py - the REINFORCE update
# --------------------------------------------------------------------------

def test_positive_reward_makes_action_more_likely():
    """The update multiplied by -advantage and then subtracted, which is
    ascent on the loss: the network was trained to MINIMISE reward."""
    random.seed(0); np.random.seed(0)
    net = PolicyNetwork(learning_rate=1e-2)
    s, t, action = np.random.rand(64) * 0.5, np.zeros(32), 4

    def p():
        x = np.concatenate([s, t])
        h = np.maximum(0, x @ net.w1 + net.b1)
        lg = h @ net.w2 + net.b2
        e = np.exp(lg - lg.max())
        return (e / e.sum())[action]

    for _ in range(64):
        net.store_experience(Experience(s, t, action, +1.0, s, False))
    before = p()
    for _ in range(20):
        net.train_step(32)
    assert p() > before, "positive reward must increase the action's probability"


def test_negative_reward_makes_action_less_likely():
    random.seed(0); np.random.seed(0)
    net = PolicyNetwork(learning_rate=1e-2)
    s, t, action = np.random.rand(64) * 0.5, np.zeros(32), 4

    def p():
        x = np.concatenate([s, t])
        h = np.maximum(0, x @ net.w1 + net.b1)
        lg = h @ net.w2 + net.b2
        e = np.exp(lg - lg.max())
        return (e / e.sum())[action]

    for _ in range(64):
        net.store_experience(Experience(s, t, action, -1.0, s, False))
    before = p()
    for _ in range(20):
        net.train_step(32)
    assert p() < before, "negative reward must decrease the action's probability"


def test_n_step_return_is_discounted_and_truncates():
    net = PolicyNetwork(n_step=4, gamma=0.5)
    for r in (1.0, 2.0, 4.0, 8.0, 16.0):
        net.store_experience(Experience(np.zeros(64), np.zeros(32), 0, r, np.zeros(64), False))
    assert net._n_step_return(0) == 4.0        # 1 + .5*2 + .25*4 + .125*8
    assert net._n_step_return(3) == 16.0       # 8 + .5*16, window hits the end
    assert net._n_step_return(4) == 16.0       # nothing follows


def test_n_step_return_truncates_at_an_episode_boundary():
    """The vectorized learner pools interleaved worker chunks and marks each
    chunk's last step done. An n-step return must STOP at a done step so it
    never sums rewards from the next (unrelated) worker's chunk sitting beside
    it in the buffer. Without the break, index 0 would read all four rewards."""
    net = PolicyNetwork(n_step=4, gamma=1.0)
    # chunk A: two steps, the second marked done; chunk B: two more steps.
    net.store_experience(Experience(np.zeros(64), np.zeros(32), 0, 1.0, np.zeros(64), False))
    net.store_experience(Experience(np.zeros(64), np.zeros(32), 0, 2.0, np.zeros(64), True))
    net.store_experience(Experience(np.zeros(64), np.zeros(32), 0, 4.0, np.zeros(64), False))
    net.store_experience(Experience(np.zeros(64), np.zeros(32), 0, 8.0, np.zeros(64), True))
    assert net._n_step_return(0) == 3.0, "must stop at the done step (1+2), not cross into chunk B"
    assert net._n_step_return(1) == 2.0, "a done step's own return is just itself"
    assert net._n_step_return(2) == 12.0, "next chunk accrues independently (4+8)"


def test_train_step_signals_no_training_with_none():
    """The loss is -log(p)*advantage and advantage is routinely negative, so a
    valid training step can return a negative loss. train_step must return None
    only when it did NOT train, so the caller does not mistake a negative loss
    for 'no training' (which froze the logged loss curve)."""
    net = PolicyNetwork()
    assert net.train_step(32) is None, "empty buffer must signal None"
    s, t = np.random.rand(64) * 0.5, np.zeros(32)
    for _ in range(64):
        # Negative reward -> negative advantage -> negative loss, but it DID train.
        net.store_experience(Experience(s, t, 0, -1.0, s, False))
    loss = net.train_step(32)
    assert loss is not None, "a real training step must not return None"
    assert isinstance(loss, float)


def test_experience_buffer_is_bounded():
    """The amortised trim lets the buffer overrun by up to 25% but must keep it
    bounded, not grow without limit."""
    net = PolicyNetwork()
    net.max_buffer_size = 100
    s, t = np.zeros(64), np.zeros(32)
    for _ in range(1000):
        net.store_experience(Experience(s, t, 0, 0.0, s, False))
    assert len(net.experiences) <= net.max_buffer_size * 5 // 4
    assert len(net.experiences) >= net.max_buffer_size


def test_n_step_1_is_the_immediate_reward():
    """n_step=1 must reproduce the original behaviour exactly, so shipped
    configs are unaffected by the credit-assignment change."""
    net = PolicyNetwork(n_step=1)
    for r in (1.0, 2.0, 4.0):
        net.store_experience(Experience(np.zeros(64), np.zeros(32), 0, r, np.zeros(64), False))
    assert [net._n_step_return(i) for i in range(3)] == [1.0, 2.0, 4.0]


# --------------------------------------------------------------------------
# policy.py - state encoding
# --------------------------------------------------------------------------

def test_state_encoding_stays_in_unit_range():
    """map_id / 255 ranged to ~42 in FireRed (map_id is bank<<8|num), so one
    input dominated the first layer."""
    net = PolicyNetwork()
    cases = [
        _state(4, 10, party=[], bank=3, num=0, badges=0),        # Pallet Town
        _state(5, 6, bank=3, num=20),                            # Route 2
        _state(17, 45, bank=1, num=0),                           # Viridian Forest
        _state(6, 11, bank=4, num=3, badges=0),                  # Oak's lab
        _state(1, 1, party=[Pokemon(412, 100, 1, 1)] * 6, bank=42, num=127),
    ]
    for s in cases:
        e = net.encode_state(s)
        assert e.min() >= 0.0 and e.max() <= 1.0, f"out of range: {e.min()}..{e.max()}"


def test_distinct_maps_encode_distinctly():
    net = PolicyNetwork()
    a = net.encode_state(_state(5, 6, bank=3, num=20))[:4]
    b = net.encode_state(_state(5, 6, bank=4, num=3))[:4]
    assert not np.allclose(a, b), "different maps must not collide"


# --------------------------------------------------------------------------
# unit_tests.py - the persistent-condition defect class
# --------------------------------------------------------------------------

def test_party_reorder_is_not_an_evolution():
    """pokemon_evolved compared species BY SLOT. Sending a Pokemon out can
    move it between slots, so any reorder scored +20 - and it was the only
    repeatable Tier 3 test, so the agent farmed it."""
    rw = UnitTestRewarder(_cfg())
    a = [Pokemon(56, 12, 30, 30), Pokemon(4, 13, 30, 30), Pokemon(25, 10, 20, 20)]
    reordered = [a[1], a[0], a[2]]
    t = {"type": "pokemon_evolved", "id": "x", "tier": 3, "reward": 20}
    assert rw._eval_test(t, _state(party=a), _state(party=reordered)) is False


def test_real_evolution_still_scores():
    rw = UnitTestRewarder(_cfg())
    before = [Pokemon(4, 16, 30, 30)]     # Charmander
    after = [Pokemon(5, 16, 30, 30)]      # Charmeleon
    t = {"type": "pokemon_evolved", "id": "x", "tier": 3, "reward": 20}
    assert rw._eval_test(t, _state(party=before), _state(party=after)) is True


def test_whiteout_charges_once_per_faint():
    """all_fainted is a STATE that persists for many steps; a whiteout is an
    EVENT worth -50 once. Charging per step cost two of fifteen seeds -3452
    and -2702 and flipped a whole experiment's mean negative."""
    rw = UnitTestRewarder(_cfg())
    fainted = _state(party=[Pokemon(4, 13, 0, 30)])
    charges = 0
    for _ in range(200):
        _total, b, _f = rw.reward(fainted, fainted)
        if b.penalties <= -1:
            charges += 1
    assert charges == 1, f"expected one -50 charge, got {charges}"


def test_whiteout_can_charge_again_after_recovery():
    rw = UnitTestRewarder(_cfg())
    down = _state(party=[Pokemon(4, 13, 0, 30)])
    up = _state(party=[Pokemon(4, 13, 30, 30)])
    charges = 0
    prev = up
    for curr in [down] * 20 + [up] * 20 + [down] * 20:
        _total, b, _f = rw.reward(prev, curr)
        if b.penalties <= -1:
            charges += 1
        prev = curr
    assert charges == 2, f"a second genuine whiteout must score, got {charges}"


def test_healthy_party_is_never_charged_a_whiteout():
    rw = UnitTestRewarder(_cfg())
    s = _state(party=[Pokemon(4, 13, 30, 30)])
    total_pen = 0.0
    for _ in range(200):
        _t, b, _f = rw.reward(s, s)
        total_pen += b.penalties
    assert total_pen > -5.0, f"only stall/step cost expected, got {total_pen}"


def test_stall_penalty_fires_once_per_stall():
    rw = UnitTestRewarder(_cfg())
    s = _state()
    big = sum(1 for _ in range(300) if (rw.reward(s, s)[1].penalties or 0) <= -0.4)
    assert big <= 1, f"stall should be charged once, was charged {big} times"


# --------------------------------------------------------------------------
# unit_tests.py - location resolution
# --------------------------------------------------------------------------

def _real_map_names():
    import json
    p = Path(__file__).resolve().parent.parent / "data" / "firered_maps.json"
    return [normalize(v) for v in json.loads(p.read_text())["maps"].values()]


def test_every_location_target_resolves():
    """334 location_changed_to tests carry guide-side names. All must resolve
    to a real map, match a map class, or be explicitly excluded."""
    import json
    maps = _real_map_names()

    def ok(target):
        t = normalize(target)
        if not t or t in LOCATION_NOT_A_PLACE:
            return True
        k = LOCATION_CLASSES.get(t)
        if k:
            return any(k in m for m in maps)
        t = LOCATION_ALIASES.get(t, t)
        return any(m == t or m.startswith(t + " ") for m in maps)

    bundles = json.loads(Path(BUNDLES).read_text()).get("bundles", {})
    unresolved = [
        t.get("target") for v in bundles.values() for t in v.get("tests", [])
        if t.get("type") == "location_changed_to" and not ok(t.get("target", ""))
    ]
    assert not unresolved, f"{len(unresolved)} unresolved: {unresolved[:10]}"


def test_route_2_does_not_satisfy_route_22():
    """Prefix matching must be anchored on a word boundary."""
    rw = UnitTestRewarder(_cfg())
    t = {"type": "location_changed_to", "target": "ROUTE 2", "id": "x"}
    prev = _state(bank=3, num=0)                     # PALLET TOWN
    on_22 = _state(bank=3, num=41)                   # ROUTE 22
    assert "ROUTE 22" in on_22.map_name
    assert rw._eval_test(t, prev, on_22) is False


def test_no_class_target_once_id_collides_across_bundles():
    """`fired_once` keys on the bare id, so a class-target once-test sharing an
    id across town bundles (exited_to_pokemon_center_interior in 5 bundles)
    would let exiting one town's Center suppress every other. Those ids are
    scoped per bundle by tools/scope_class_once_ids.py; verify none collide."""
    import json
    class_targets = {normalize(x) for x in LOCATION_CLASSES}
    bundles = json.loads(Path(BUNDLES).read_text()).get("bundles", {})
    seen = {}
    collisions = []
    for bkey, bundle in bundles.items():
        for t in bundle.get("tests", []):
            if not t.get("once"):
                continue
            tgt = normalize(t.get("target") or t.get("map_name") or "")
            if tgt not in class_targets:
                continue
            tid = t["id"]
            if tid in seen and seen[tid] != bkey:
                collisions.append((tid, seen[tid], bkey))
            seen[tid] = bkey
    assert not collisions, f"class-target once ids collide across bundles: {collisions[:5]}"


def test_city_milestones_stay_shared():
    """The flip side: a real milestone like reached_cerulean_city SHOULD keep
    one id across bundles - you reach Cerulean once. Scoping must not have
    touched these."""
    import json
    bundles = json.loads(Path(BUNDLES).read_text()).get("bundles", {})
    for bundle in bundles.values():
        for t in bundle.get("tests", []):
            if t.get("id", "").startswith("reached_") and t["id"].endswith("_city"):
                assert "@" not in t["id"], f"a city milestone was wrongly scoped: {t['id']}"


def test_map_class_matches_any_member():
    rw = UnitTestRewarder(_cfg())
    t = {"type": "location_changed_to", "target": "POKEMON CENTER INTERIOR", "id": "x"}
    prev = _state(bank=3, num=2)                     # PEWTER CITY
    pc = _state(bank=6, num=5)                       # PEWTER CITY POKEMON CENTER 1F
    assert rw._eval_test(t, prev, pc) is True


# --------------------------------------------------------------------------
# The catch action path
# --------------------------------------------------------------------------

def test_ball_count_recognises_every_ball_type():
    """Gen 3 item ids 1..12 are the ball types."""
    s = _state()
    s.items = {1: 1, 4: 3, 12: 2, 13: 99, 0: 5}   # 13 and 0 are not balls
    assert s.ball_count == 6


def test_catch_requires_a_ball():
    s = _state()
    s.in_battle = True
    s.battle_type = 4          # wild
    s.items = {}
    assert s.is_catchable_battle is False
    s.items = {4: 1}
    assert s.is_catchable_battle is True


def test_trainer_battles_are_never_catchable():
    s = _state()
    s.in_battle = True
    s.battle_type = 4 | 8      # BATTLE_TYPE_TRAINER
    s.items = {4: 5}
    assert s.is_trainer_battle is True
    assert s.is_catchable_battle is False


def test_full_party_is_never_catchable():
    """With six in the party the game refuses the throw WITHOUT consuming a
    ball, so attempt_catch's ball-count signal reads as "menu not ready" and
    it retries forever. Two of three runs hung outright on this."""
    s = _state(party=[Pokemon(4, 13, 30, 30)] * 6)
    s.in_battle = True
    s.battle_type = 4
    s.items = {4: 5}
    assert s.is_catchable_battle is False
    s.party = s.party[:5]
    assert s.is_catchable_battle is True


def test_safari_battles_are_never_catchable():
    s = _state()
    s.in_battle = True
    s.battle_type = 4 | (1 << 7)   # BATTLE_TYPE_SAFARI
    s.items = {4: 5}
    assert s.is_catchable_battle is False


def test_catch_objective_is_scoped_and_consumed():
    """Narrowly gated: only an unfired Tier 3 party_size_increased in scope
    should keep the agent in a battle. A broad reading would stop it fleeing
    anything, which is the behaviour auto-escape exists to prevent."""
    rw = UnitTestRewarder(_cfg())
    pallet = _state(bank=3, num=0, badges=0)
    assert rw.has_pending_catch_objective(pallet) is True
    # Once every such test has fired, the objective is gone.
    bundle = rw._get_bundle(pallet, pallet)
    for t in bundle.get("tests", []):
        if int(t.get("tier", 1)) == 3 and t.get("type") == "party_size_increased":
            rw.fired_once.add(str(t.get("id", "")))
    assert rw.has_pending_catch_objective(pallet) is False


def test_catch_objective_off_when_tier3_disabled():
    cfg = _cfg()
    cfg.enable_tier3 = False
    rw = UnitTestRewarder(cfg)
    assert rw.has_pending_catch_objective(_state(bank=3, num=0, badges=0)) is False


def test_catch_scores_only_if_the_window_spans_the_growth():
    """_handle_battle catches INSIDE a step. Re-reading prev afterwards made
    party_size_increased compare 6 > 6, so every successful catch scored
    exactly zero. The harness must reward against the PRE-battle state."""
    rw = UnitTestRewarder(_cfg())
    five = _state(party=[Pokemon(4, 13, 30, 30)] * 5)
    six = _state(party=[Pokemon(4, 13, 30, 30)] * 6)
    rw.reward(five, five)          # establish the high-water mark at 5
    t = {"type": "party_size_increased", "id": "pokemon_caught",
         "tier": 3, "reward": 30, "once": True}
    assert rw._eval_test(t, six, six) is False, "post-battle prev swallows the catch"
    assert rw._eval_test(t, five, six) is True, "spanning window must score it"


def test_hp_fraction_is_clamped():
    """current_hp and max_hp are separate non-atomic u16 reads, so
    current_hp > max_hp is reachable. It feeds straight into encode_state."""
    assert Pokemon(4, 13, 30, 1).hp_fraction == 1.0
    assert Pokemon(4, 13, 0, 0).hp_fraction == 0.0
    assert Pokemon(4, 13, 15, 30).hp_fraction == 0.5


def test_encoding_survives_a_torn_hp_read():
    net = PolicyNetwork()
    s = _state(party=[Pokemon(4, 13, 999, 1)])
    e = net.encode_state(s)
    assert e.max() <= 1.0, f"torn HP read escaped the encoding bound: {e.max()}"


def test_coord_in_region_fires_on_entry_not_on_standing():
    """A raw predicate on curr; its only repeat-suppression was `once` in the
    data plus use_once_constraints, which is an exposed config knob. With it
    off, 137 tests would pay +2.0 per step for standing still."""
    cfg = _cfg()
    cfg.use_once_constraints = False
    rw = UnitTestRewarder(cfg)
    t = {"type": "coord_in_region", "id": "r", "tier": 2, "reward": 2.0,
         "minX": 5, "maxX": 15, "minY": 5, "maxY": 15}
    outside, inside, deeper = _state(1, 1), _state(10, 10), _state(11, 11)
    assert rw._eval_test(t, outside, inside) is True, "entering must score"
    assert rw._eval_test(t, inside, deeper) is False, "standing must not score"
    assert rw._eval_test(t, inside, inside) is False


def test_level_increased_uses_a_high_water_mark():
    """once:False with no guard scored any RECOVERY as a gain, so a party
    slot reading short for one frame paid +5 on the rebound, repeatably."""
    rw = UnitTestRewarder(_cfg())
    full = _state(party=[Pokemon(4, 13, 30, 30), Pokemon(25, 10, 20, 20)])
    short = _state(party=[Pokemon(4, 13, 30, 30)])
    t = {"type": "level_increased", "id": "lv", "tier": 2, "reward": 5}
    rw.reward(full, full)                     # high-water at 23
    assert rw._eval_test(t, short, full) is False, "recovery is not a level up"
    higher = _state(party=[Pokemon(4, 14, 30, 30), Pokemon(25, 10, 20, 20)])
    assert rw._eval_test(t, full, higher) is True, "a real level up still scores"


def test_reset_episode_clears_high_water_marks():
    """Leaving them set makes party_size_increased and badge_count_increased
    permanently unfireable in every episode after the first."""
    rw = UnitTestRewarder(_cfg())
    rw.reward(_state(party=[Pokemon(4, 13, 30, 30)] * 5),
              _state(party=[Pokemon(4, 13, 30, 30)] * 5))
    assert rw._max_party == 5
    rw.reset_episode()
    assert rw._max_party == 0 and rw._max_badges == 0
    assert rw._start_badges is None and rw._max_total_level == 0


# --------------------------------------------------------------------------
# config.py
# --------------------------------------------------------------------------

def test_top_level_battle_flags_survive_from_dict():
    """Both were declared on the dataclass but never read in from_dict, so
    every config that set them was silently ignored."""
    from tesserack.config import ExperimentConfig
    c = ExperimentConfig.from_dict({
        "auto_escape_battles": False,
        "catch_when_rewarded": False,
    })
    assert c.auto_escape_battles is False
    assert c.catch_when_rewarded is False


def test_config_round_trips():
    from tesserack.config import ExperimentConfig
    c = ExperimentConfig.from_dict({"auto_escape_battles": False, "seed": 7})
    again = ExperimentConfig.from_dict(c.to_dict())
    assert again.auto_escape_battles is False and again.seed == 7


def _state_with_grid(grid=None, visited=None, bearing=None):
    return GameState(map_id=0x0300, player_x=5, player_y=6, map_bank=3, map_num=0,
                     local_obstacles=grid, local_visited=visited, bearing=bearing)


def test_goal_bearing_encodes_direction_in_unit_range():
    """A north bearing (0,-1) must land at slots 57..59 as (0.5, 0.0, 1.0) -
    shifted into [0,1] so the state-vector invariant holds; off writes nothing."""
    from tesserack.policy import BEARING_OFFSET
    net = PolicyNetwork(state_dim=128, use_goal_bearing=True)
    enc = net.encode_state(_state_with_grid(bearing=(0.0, -1.0, 1.0)))  # north
    assert list(enc[BEARING_OFFSET:BEARING_OFFSET + 3]) == [0.5, 0.0, 1.0]
    assert enc.min() >= 0.0 and enc.max() <= 1.0
    off = PolicyNetwork(state_dim=128).encode_state(_state_with_grid(bearing=(0.0, -1.0, 1.0)))
    assert list(off[BEARING_OFFSET:BEARING_OFFSET + 3]) == [0.0, 0.0, 0.0]


def test_collision_grid_off_leaves_tail_slots_zero():
    """Default (grid off) must not touch indices 32.. so old policies and the
    no-grid A/B arm encode exactly as before."""
    net = PolicyNetwork()  # use_collision_grid defaults False
    enc = net.encode_state(_state_with_grid(tuple([1.0] * 25)))
    assert np.all(enc[32:] == 0.0), "tail slots must stay zero when the grid is off"


def test_collision_grid_on_writes_the_patch():
    """With the grid on, the 25-value walkability patch lands at indices 32..56
    and the rest of the tail stays zero."""
    net = PolicyNetwork(use_collision_grid=True)
    grid = tuple((i % 2) * 1.0 for i in range(25))  # alternating 0/1
    enc = net.encode_state(_state_with_grid(grid))
    assert list(enc[32:57]) == list(grid), "walkability patch must occupy 32..56"
    assert np.all(enc[57:] == 0.0), "slots past the patch stay zero"
    assert enc.min() >= 0.0 and enc.max() <= 1.0, "encoding must stay in [0,1]"


def test_collision_grid_on_but_missing_is_safe():
    """Grid on but no data (pre-boot / between maps) must not crash or write."""
    net = PolicyNetwork(use_collision_grid=True)
    enc = net.encode_state(_state_with_grid(None))
    assert np.all(enc[32:] == 0.0)


def test_collision_grid_flag_survives_save_load(tmp_path=None):
    """A grid-trained policy must reload with the grid ON, or eval would run it
    blind (zeroed tail inputs) and mis-measure it."""
    import tempfile, os
    net = PolicyNetwork(use_collision_grid=True)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "g.npz")
    net.save(p)
    reloaded = PolicyNetwork()  # constructed grid-OFF, like the eval harness
    assert reloaded.use_collision_grid is False
    reloaded.load(p)
    assert reloaded.use_collision_grid is True, "grid flag must be restored on load"


def test_visited_grid_writes_its_own_patch_without_touching_the_obstacle_patch():
    """The visited memory patch lands at 60..84 and does not collide with the
    collision patch (32..56). Needs state_dim=128 for the room."""
    from tesserack.policy import OBSTACLE_OFFSET, VISITED_OFFSET, VISITED_SCALE
    net = PolicyNetwork(state_dim=128, use_collision_grid=True, use_visited_grid=True)
    obst = tuple([1.0] * 25)
    vis = tuple((i % 2) * 1.0 for i in range(25))
    enc = net.encode_state(_state_with_grid(grid=obst, visited=vis))
    assert list(enc[OBSTACLE_OFFSET:OBSTACLE_OFFSET + 25]) == list(obst)
    # visited patch is scaled down to avoid dominating the hidden layer
    assert np.allclose(enc[VISITED_OFFSET:VISITED_OFFSET + 25],
                       np.array(vis) * VISITED_SCALE)
    assert enc.min() >= 0.0 and enc.max() <= 1.0


def test_visited_grid_off_writes_nothing():
    net = PolicyNetwork(state_dim=128, use_visited_grid=False)
    enc = net.encode_state(_state_with_grid(visited=tuple([1.0] * 25)))
    from tesserack.policy import VISITED_OFFSET
    assert np.all(enc[VISITED_OFFSET:] == 0.0)


def test_architecture_and_flags_survive_save_load():
    """state_dim and the inference flags must round-trip, or a dim-128 feature
    policy loaded into the dim-64 eval harness would mismatch w1 and crash / run
    blind."""
    import tempfile, os
    net = PolicyNetwork(state_dim=128, use_collision_grid=True, use_visited_grid=True)
    p = os.path.join(tempfile.mkdtemp(), "a.npz")
    net.save(p)
    reloaded = PolicyNetwork(state_dim=64)  # like the eval harness default
    reloaded.load(p)
    assert reloaded.state_dim == 128
    assert reloaded.use_collision_grid is True
    assert reloaded.use_visited_grid is True
    # and it can actually encode at the restored dim without shape error
    enc = reloaded.encode_state(_state_with_grid(visited=tuple([1.0] * 25)))
    assert len(enc) == 128


def _prob(net, s, t, action):
    x = np.concatenate([s, t])
    h = np.maximum(0, x @ net.w1 + net.b1)
    lg = h @ net.w2 + net.b2
    e = np.exp(lg - lg.max())
    return (e / e.sum())[action]


def _value(net, s, t):
    x = np.concatenate([s, t])
    h = np.maximum(0, x @ net.w1 + net.b1)
    return float(h @ net.w_v + net.b_v)


def test_value_baseline_learns_the_return():
    """The value head must regress toward the returns it sees. If the value
    gradient sign were flipped it would diverge instead of converging."""
    random.seed(0); np.random.seed(0)
    net = PolicyNetwork(learning_rate=1e-2, use_value_baseline=True)
    s, t, action, G = np.random.rand(64) * 0.5, np.zeros(32), 4, 3.0
    for _ in range(64):
        net.store_experience(Experience(s, t, action, G, s, False))
    v0 = _value(net, s, t)
    for _ in range(300):
        net.train_step(32)
    v1 = _value(net, s, t)
    assert abs(v1 - G) < abs(v0 - G), "value must move toward the observed return"
    assert abs(v1 - G) < 0.6, f"value should approach the return, got {v1:.2f} vs {G}"


def test_value_baseline_stops_pushing_once_value_catches_up():
    """The point of the baseline: advantage = return - V(s) shrinks to ~0 as V
    learns the return, so the policy plateaus, whereas plain REINFORCE keeps
    climbing on the raw return. If the advantage did NOT subtract V (the
    mutation), the baseline net would keep climbing exactly like plain."""
    s, t, action, G = np.random.RandomState(3).rand(64) * 0.5, np.zeros(32), 4, 1.0

    def climb(use_baseline):
        random.seed(3); np.random.seed(3)
        net = PolicyNetwork(learning_rate=5e-3, use_value_baseline=use_baseline)
        for _ in range(64):
            net.store_experience(Experience(s, t, action, G, s, False))
        for _ in range(120):
            net.train_step(32)
        p_mid = _prob(net, s, t, action)
        for _ in range(200):
            net.train_step(32)
        return _prob(net, s, t, action) - p_mid  # late climb

    base_climb = climb(True)
    plain_climb = climb(False)
    assert base_climb < plain_climb, (
        f"baseline should plateau (late climb {base_climb:.4f}) while plain "
        f"REINFORCE keeps pushing ({plain_climb:.4f})")


def test_value_baseline_off_leaves_the_value_head_untouched():
    """Default (baseline off) must not train the value head at all, so an
    old REINFORCE run is byte-identical and old saved policies load unchanged."""
    random.seed(0); np.random.seed(0)
    net = PolicyNetwork(learning_rate=1e-2)  # use_value_baseline defaults False
    w_v0, b_v0 = net.w_v.copy(), net.b_v
    s, t = np.random.rand(64) * 0.5, np.zeros(32)
    for _ in range(64):
        net.store_experience(Experience(s, t, 4, 1.0, s, False))
    for _ in range(20):
        net.train_step(32)
    assert np.array_equal(net.w_v, w_v0) and net.b_v == b_v0, \
        "value head must be untouched when the baseline is off"


# --------------------------------------------------------------------------
# harness.py - forward goal-bearing target and the progression reward
# --------------------------------------------------------------------------

def _bare_harness(progression_reward=1.0):
    """A Harness with only the fields the bearing/progression logic touches -
    no emulator, no policy - mirroring what __init__ builds for those."""
    h = Harness.__new__(Harness)
    h._name_to_map = {name: bn for bn, name in MAP_NAMES.items()}
    h._maps_seen = set()
    h._progression_reward = progression_reward
    h._progress_map_idx = {
        h._name_to_map[cp["map_visited"]]: i
        for i, cp in enumerate(CHECKPOINTS)
        if cp.get("map_visited") in h._name_to_map
    }
    h._max_progress_idx = None
    return h


def test_bearing_target_points_forward_not_backward():
    """The refuted bug: CHECKPOINTS lists Viridian City (cp2) before Route 2
    (cp3), so "first checkpoint map not yet seen" aimed BACKWARD at Viridian
    City from the Route-2 start. The forward rule anchors to the furthest map
    already reached and targets the NEXT one - Viridian Forest."""
    h = _bare_harness()
    h._maps_seen = {h._name_to_map["ROUTE 2"]}
    assert h._bearing_target() == h._name_to_map["VIRIDIAN FOREST"]
    assert h._bearing_target() != h._name_to_map["VIRIDIAN CITY"]


def test_bearing_target_at_run_start_is_the_first_progression_map():
    """With nothing seen (frontier behind everything) the target is the first
    progression map, so a Pallet-Town start still aims forward at Viridian."""
    h = _bare_harness()
    assert h._bearing_target() == h._name_to_map["VIRIDIAN CITY"]


def test_bearing_target_none_once_every_progression_map_is_seen():
    h = _bare_harness()
    h._maps_seen = {bn for bn in h._progress_map_idx}
    assert h._bearing_target() is None


def test_progression_reward_fires_once_per_new_forward_map():
    """Pays only for advancing the frontier: not the start map, not a re-entry,
    not a backtrack to an earlier map - and again when it pushes past."""
    h = _bare_harness(progression_reward=1.0)
    route2 = h._name_to_map["ROUTE 2"]
    forest = h._name_to_map["VIRIDIAN FOREST"]
    pewter = h._name_to_map["PEWTER CITY"]
    vcity = h._name_to_map["VIRIDIAN CITY"]
    assert h._progression_bonus(route2, route2) == 0.0   # start seeds the mark
    assert h._progression_bonus(route2, forest) == 1.0   # forward: pays
    assert h._progression_bonus(forest, forest) == 0.0   # re-entry: no repeat
    assert h._progression_bonus(forest, vcity) == 0.0    # backtrack: nothing
    assert h._progression_bonus(vcity, pewter) == 1.0    # further forward: pays


def test_progression_reward_off_pays_nothing():
    h = _bare_harness(progression_reward=0.0)
    assert h._progression_bonus(h._name_to_map["ROUTE 2"],
                                h._name_to_map["VIRIDIAN FOREST"]) == 0.0


class _FakeReader:
    """Stands in for StateReader so _annotate_bearing can be exercised without an
    emulator: it only calls read_connections() and read_warps()."""
    def __init__(self, conns=(), warps=()):
        self._conns, self._warps = list(conns), list(warps)

    def read_connections(self):
        return self._conns

    def read_warps(self):
        return self._warps


def _bearing_harness(conns=(), warps=()):
    h = _bare_harness()
    h._conn_graph = {}
    h.state_reader = _FakeReader(conns, warps)
    return h


def test_bearing_routes_through_a_warp_when_no_connection():
    """The whole point of warp handling: Route 2 reaches Viridian Forest only
    through a gate warp, never a connection. The bearing must point at the warp
    tile - here south of the player - not go dark."""
    h = _bearing_harness()
    route2 = h._name_to_map["ROUTE 2"]
    forest = h._name_to_map["VIRIDIAN FOREST"]
    h._maps_seen = {route2}                       # target becomes the forest
    h.state_reader = _FakeReader(warps=[(forest[0], forest[1], 5, 13)])
    st = _state(x=5, y=6, bank=route2[0], num=route2[1])
    h._annotate_bearing(st)
    assert st.bearing == (0.0, 1.0, 1.0)          # warp tile is south (y 13 > 6)


def test_bearing_prefers_the_nearest_warp_tile_to_the_same_map():
    """Route 2 has two tiles into the forest gate; point at the closer one."""
    h = _bearing_harness()
    route2 = h._name_to_map["ROUTE 2"]
    forest = h._name_to_map["VIRIDIAN FOREST"]
    h._maps_seen = {route2}
    h.state_reader = _FakeReader(warps=[(forest[0], forest[1], 5, 51),
                                        (forest[0], forest[1], 8, 6)])
    st = _state(x=5, y=6, bank=route2[0], num=route2[1])
    h._annotate_bearing(st)
    assert st.bearing == (1.0, 0.0, 1.0)          # nearer tile (8,6) is east


def test_bearing_still_uses_connection_direction():
    """A connection hop keeps its compass step (regression on the old path)."""
    h = _bearing_harness()
    route2 = h._name_to_map["ROUTE 2"]
    forest = h._name_to_map["VIRIDIAN FOREST"]
    h._maps_seen = {route2}
    h.state_reader = _FakeReader(conns=[(2, forest[0], forest[1])])  # 2 = North
    st = _state(x=5, y=6, bank=route2[0], num=route2[1])
    h._annotate_bearing(st)
    assert st.bearing == (0.0, -1.0, 1.0)


def test_bearing_unavailable_when_no_path_is_known():
    h = _bearing_harness()
    route2 = h._name_to_map["ROUTE 2"]
    h._maps_seen = {route2}
    st = _state(x=5, y=6, bank=route2[0], num=route2[1])
    h._annotate_bearing(st)
    assert st.bearing == (0.0, 0.0, 0.0)


def test_progression_reward_ignores_non_progression_maps():
    """A map with no checkpoint (e.g. a random route) never pays and never
    advances the frontier."""
    h = _bare_harness(progression_reward=1.0)
    route2 = h._name_to_map["ROUTE 2"]
    forest = h._name_to_map["VIRIDIAN FOREST"]
    non_cp = (7, 99)   # not a progression map
    assert h._progression_bonus(route2, non_cp) == 0.0
    assert h._progression_bonus(route2, forest) == 1.0   # frontier intact


# --------------------------------------------------------------------------
# frontier.py - the exploration planner
# --------------------------------------------------------------------------

def test_bfs_first_step_takes_the_shortest_route():
    from tesserack.frontier import bfs_first_step
    walk = {(x, 0) for x in range(4)} | {(0, y) for y in range(3)}
    assert bfs_first_step(walk, (0, 0), {(3, 0)}) == "right"
    assert bfs_first_step(walk, (0, 0), {(0, 2)}) == "down"


def test_bfs_first_step_none_when_unreachable_or_already_there():
    from tesserack.frontier import bfs_first_step
    walk = {(0, 0), (2, 0)}                      # gap at (1,0)
    assert bfs_first_step(walk, (0, 0), {(2, 0)}) is None
    assert bfs_first_step(walk, (0, 0), {(0, 0)}) is None


def test_tile_frontier_is_the_boundary_of_where_we_have_stepped():
    from tesserack.frontier import tile_frontier
    walk = {(0, 0), (1, 0), (2, 0)}
    assert tile_frontier(walk, {(0, 0)}) == {(1, 0)}
    assert tile_frontier(walk, {(0, 0), (1, 0), (2, 0)}) == set()   # all visited


class _FakePlanReader:
    def __init__(self, walkable, warps=(), conns=()):
        self._w, self._warps, self._conns = walkable, list(warps), list(conns)

    def read_walkable_grid(self):
        return (self._w, 0, 0)

    def read_warps(self):
        return self._warps

    def read_connections(self):
        return self._conns


def test_frontier_planner_paths_toward_the_forward_gate():
    """On Route 2 a warp leads to the forward target's map; the planner should
    BFS straight for that warp tile."""
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    forest = p._name_to_map["VIRIDIAN FOREST"]
    route2 = p._name_to_map["ROUTE 2"]
    walk = {(x, 0) for x in range(4)}
    reader = _FakePlanReader(walk, warps=[(forest[0], forest[1], 3, 0)])
    st = _state(x=0, y=0, bank=route2[0], num=route2[1])
    assert p.act(st, reader) == "right"


def test_frontier_planner_falls_back_to_tile_exploration():
    """With no gates, it heads for a tile frontier rather than freezing."""
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    route2 = p._name_to_map["ROUTE 2"]
    walk = {(x, 0) for x in range(4)}
    reader = _FakePlanReader(walk, warps=[])
    st = _state(x=1, y=0, bank=route2[0], num=route2[1])
    assert p.act(st, reader) in ("left", "right")


def test_frontier_planner_explicit_target_overrides_checkpoint_forward():
    """set_target is how the guide bridge points the planner at an LLM-issued
    navigate task's destination, which need not be the next checkpoint map."""
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    route2 = p._name_to_map["ROUTE 2"]
    cerulean = p._name_to_map["CERULEAN CITY"]     # far past the next checkpoint
    p.set_target(*cerulean)
    assert p._forward_target() == cerulean
    walk = {(x, 0) for x in range(4)}
    reader = _FakePlanReader(walk, warps=[(cerulean[0], cerulean[1], 3, 0)])
    st = _state(x=0, y=0, bank=route2[0], num=route2[1])
    assert p.act(st, reader) == "right"


def test_frontier_planner_clears_explicit_target_on_arrival():
    """Once the player stands on the explicit target's map, it clears - the
    planner reverts to forward-checkpoint exploration rather than staying
    pinned to a task that is already done."""
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    forest = p._name_to_map["VIRIDIAN FOREST"]
    p.set_target(*forest)
    reader = _FakePlanReader({(0, 0)}, warps=[])
    st = _state(x=0, y=0, bank=forest[0], num=forest[1])
    p.act(st, reader)
    assert p._explicit_target is None


def test_frontier_planner_clear_target_reverts_to_checkpoint_forward():
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    cerulean = p._name_to_map["CERULEAN CITY"]
    p.set_target(*cerulean)
    p.clear_target()
    assert p._forward_target() == p._name_to_map["VIRIDIAN CITY"]  # first checkpoint


def test_edge_tiles_rejects_a_region_disconnected_from_the_true_boundary():
    """The bug that made the split-map problem worse than it needed to be: a
    region's own local min/max is NOT the same as the map's true edge. Route
    2's south half never reaches the map's real northern row (Viridian Forest
    sits in between); edge_tiles must return empty for it, not the region's
    own (wrong) local extreme."""
    from tesserack.frontier import edge_tiles
    south = {(x, y) for x in range(4) for y in range(20, 24)}   # y 20-23
    north = {(x, y) for x in range(4) for y in range(4)}        # y 0-3
    full = south | north
    # North (dy=-1): true boundary is min-y=0, only the north region touches it.
    assert edge_tiles(full, south, (0, -1)) == set()
    assert edge_tiles(full, north, (0, -1)) == {(x, 0) for x in range(4)}


# --------------------------------------------------------------------------
# frontier.py - region-aware routing through a split map (the Route-2 /
# Viridian Forest problem: one map id, two disconnected halves)
# --------------------------------------------------------------------------

class _FakeWorld:
    """A tiny multi-map fake StateReader + driver, faithful to the mechanics
    the real planner depends on: a warp tile must be walked ONTO first, then
    crossed with a second press into the door (the tile beyond it is off the
    map's own grid); a connection crosses at the map's true edge. Lets the
    routing logic be verified in milliseconds, deterministically, instead of
    against the real (slow, noisy) emulator - the process gap that let the
    previous region-aware attempt regress without being caught early.
    """
    def __init__(self):
        self.grids = {}        # map -> set of walkable (x, y)
        self.warps = {}        # map -> [(dest_map, x, y)]
        self.conns = {}        # map -> [(dir, dest_map)]
        self.cur = None        # (map, x, y)

    def add_map(self, m, tiles, warps=(), conns=()):
        self.grids[m] = set(tiles)
        self.warps[m] = list(warps)
        self.conns[m] = list(conns)

    # ---- StateReader-like interface, scoped to self.cur's map ----
    def read_walkable_grid(self):
        g = self.grids[self.cur[0]]
        xs = max(x for x, y in g) + 1
        ys = max(y for x, y in g) + 1
        return (g, xs, ys)

    def read_warps(self):
        m = self.cur[0]
        return [(dm[0], dm[1], x, y) for dm, x, y in self.warps[m]]

    def read_connections(self):
        m = self.cur[0]
        return [(d, dm[0], dm[1]) for d, dm in self.conns[m]]

    # ---- driver ----
    def state(self):
        (bank, num), x, y = self.cur[0], self.cur[1], self.cur[2]
        return _state(x=x, y=y, bank=bank, num=num)

    def step(self, action):
        """Apply one planner action, including warp/connection crossings."""
        from tesserack.frontier import DIRS
        m, x, y = self.cur
        dx, dy = DIRS[action]
        nx, ny = x + dx, y + dy
        if (nx, ny) in self.grids[m]:
            self.cur = (m, nx, ny)
            return
        # Off this map's own grid: a warp (from the tile we are ON) or a
        # connection (from the map's true edge) triggers.
        for dm, wx, wy in self.warps[m]:
            if (x, y) == (wx, wy):
                dest = self.grids[dm]
                # Land at an arbitrary tile of the destination region - real
                # warps land at a fixed door tile; any walkable tile works for
                # this test since the exact landing spot is not being tested.
                self.cur = (dm, *next(iter(dest)))
                return
        for d, dm in self.conns[m]:
            from tesserack.state import Addresses
            if Addresses.CONNECTION_DIR.get(d) == (dx, dy):
                self.cur = (dm, *next(iter(self.grids[dm])))
                return
        # Blocked (should not happen if the planner only targets real exits).


def _route2_forest_world():
    """The real topology, generic map ids: Route (split into a south half
    bordering Viridian and a north half bordering Pewter) <-> a south gate
    <-> Viridian Forest (one contiguous region) <-> a north gate <-> the
    route's north half -> Pewter."""
    ROUTE, GATE_S, FOREST, GATE_N, PEWTER = (3, 20), (15, 0), (1, 0), (15, 3), (3, 2)
    w = _FakeWorld()
    south = {(x, y) for x in range(4) for y in range(20, 24)}
    north = {(x, y) for x in range(4) for y in range(4)}
    w.add_map(ROUTE, south | north,
             warps=[(GATE_S, 0, 20), (GATE_N, 0, 0)],
             conns=[(2, PEWTER)])              # dir 2 = N; only north half reaches it
    w.add_map(GATE_S, [(0, 0), (0, 1), (0, 2)],
             warps=[(ROUTE, 0, 0), (FOREST, 0, 2)])
    w.add_map(FOREST, {(x, y) for x in range(6) for y in range(11)},
             warps=[(GATE_S, 2, 10), (GATE_N, 2, 0)])
    w.add_map(GATE_N, [(0, 0), (0, 1), (0, 2)],
             warps=[(FOREST, 0, 0), (ROUTE, 0, 2)])
    w.add_map(PEWTER, [(0, 0)])
    w.cur = (ROUTE, 0, 20)   # start in the SOUTH half, like the real game
    return w, PEWTER


def test_planner_crosses_a_split_map_via_the_forest_to_reach_the_target():
    """The actual bug this session: the planner used to loop between the
    forest and the south half of Route 2 forever, never discovering that the
    NORTH half (reached via the forest's OTHER gate) is what borders the
    target. With region-aware exit learning it should get there."""
    from tesserack.frontier import FrontierPlanner
    w, pewter = _route2_forest_world()
    p = FrontierPlanner()
    p.set_target(*pewter)

    for _ in range(400):
        st = w.state()
        if (st.map_bank, st.map_num) == pewter:
            return  # success
        a = p.act(st, w)
        if a:
            w.step(a)
    raise AssertionError("planner never reached the target map within budget")


def test_planner_does_not_ping_pong_between_forest_and_the_wrong_half():
    """A tighter version of the same scenario: after reaching the forest and
    exiting back into the south half once, the planner must not re-enter the
    south half a second time (the ping-pong the earlier bug produced) - it
    should recognise the south half is already explored and go back through
    the forest toward the north half instead."""
    from tesserack.frontier import FrontierPlanner
    ROUTE = (3, 20)
    w, pewter = _route2_forest_world()
    p = FrontierPlanner()
    p.set_target(*pewter)

    south_region_visits = 0
    last_map = None
    for _ in range(400):
        st = w.state()
        if (st.map_bank, st.map_num) == pewter:
            break
        if (st.map_bank, st.map_num) == ROUTE and st.player_y >= 20 and last_map != ROUTE:
            south_region_visits += 1
        last_map = (st.map_bank, st.map_num)
        a = p.act(st, w)
        if a:
            w.step(a)
    assert (w.cur[0]) == pewter, "did not reach the target"
    assert south_region_visits <= 1, (
        f"re-entered the south half {south_region_visits} times - ping-ponging")


# --------------------------------------------------------------------------
# harness.py - the guide bridge: LLM navigate tasks resolved to the planner
# --------------------------------------------------------------------------

def _bare_harness_with_checker():
    """A Harness with only task_checker wired - what _resolve_task_map touches.
    No emulator, no policy, no LLM."""
    h = Harness.__new__(Harness)
    h.task_checker = TaskChecker()
    return h


def test_resolve_task_map_finds_a_known_location():
    h = _bare_harness_with_checker()
    task = Task(type=TaskType.NAVIGATE, target="Pewter City")
    bank, num = h._resolve_task_map(task)
    assert MAP_NAMES[(bank, num)] == "PEWTER CITY"


def test_resolve_task_map_is_case_insensitive():
    h = _bare_harness_with_checker()
    task = Task(type=TaskType.NAVIGATE, target="pewter city")
    assert h._resolve_task_map(task) is not None


def test_resolve_task_map_none_for_unknown_target():
    """The planner falls back to the RL policy when the LLM names something not
    in the verified 425-map table (a vague phrase, a room the guide didn't
    name) - this is what selects that fallback."""
    h = _bare_harness_with_checker()
    task = Task(type=TaskType.NAVIGATE, target="the tall grass")
    assert h._resolve_task_map(task) is None


# --------------------------------------------------------------------------
# battle.py - the real battle executor's move-scoring
# --------------------------------------------------------------------------

def test_type_effectiveness_basic_matchups():
    from tesserack.battle import type_effectiveness
    assert type_effectiveness("fire", ("grass",)) == 2.0
    assert type_effectiveness("water", ("fire",)) == 2.0
    assert type_effectiveness("electric", ("ground",)) == 0.0
    assert type_effectiveness("normal", ("ghost",)) == 0.0
    assert type_effectiveness("fighting", ("ghost",)) == 0.0


def test_type_effectiveness_dual_type_stacks_both():
    from tesserack.battle import type_effectiveness
    # Water vs Fire/Rock (e.g. a hypothetical): 2x * 2x = 4x
    assert type_effectiveness("water", ("fire", "rock")) == 4.0
    # Electric vs Water/Ground: 2x * 0x = 0 (Ground immunity wins)
    assert type_effectiveness("electric", ("water", "ground")) == 0.0


def test_species_types_known_and_unknown():
    from tesserack.battle import species_types
    assert species_types(6) == ("fire", "flying")       # Charizard
    assert species_types(1) == ("grass", "poison")       # Bulbasaur
    assert species_types(999) == ()                      # outside coverage


def test_choose_move_avoids_resisted_stab_for_a_neutral_option():
    """The exact matchup verified live this session: Mankey (Fighting) with
    Scratch/Leer/Low Kick/Karate Chop against a wild Caterpie (Bug). Fighting
    is resisted by Bug (0.5x), so Mankey's own STAB moves score WORSE than its
    plain Normal-type Scratch (1x, no resistance) - the executor should pick
    Scratch, not reflexively reach for its strongest-looking move."""
    from tesserack.battle import choose_move_index, species_types
    mankey_moves = ((10, 35), (43, 30), (67, 19), (2, 23))  # Scratch/Leer/LowKick/KarateChop
    idx = choose_move_index(mankey_moves, species_types(56), species_types(10))
    assert idx == 0  # Scratch


def test_choose_move_prefers_stab_when_not_resisted():
    """Same Mankey moveset against a Normal-type target (no resistance to
    Fighting): a STAB Fighting move (Low Kick or Karate Chop - tied here since
    Low Kick's real weight-based power is simplified to a flat value) should
    beat Scratch (Normal, no STAB, weaker even before the type multiplier)."""
    from tesserack.battle import choose_move_index, species_types
    mankey_moves = ((10, 35), (43, 30), (67, 19), (2, 23))
    idx = choose_move_index(mankey_moves, species_types(56), species_types(19))  # Rattata
    assert idx in (2, 3)  # Low Kick or Karate Chop, not Scratch


def test_choose_move_skips_status_moves_and_empty_pp():
    """Leer (status, 0 power) and an empty slot must never be chosen over a
    damaging move with PP left."""
    from tesserack.battle import choose_move_index
    moves = ((43, 30), (0, 0), (10, 0), (1, 10))  # Leer, empty, Scratch(no PP), Pound
    idx = choose_move_index(moves, (), ())
    assert idx == 3  # Pound - the only damaging move with PP


def test_choose_move_falls_back_to_any_pp_when_nothing_scores():
    """All status/unknown moves: still returns a move with PP rather than
    freezing (the game's own Struggle-on-empty-PP handles the true dead end)."""
    from tesserack.battle import choose_move_index
    moves = ((43, 0), (39, 5), (0, 0), (0, 0))  # Leer(no PP), Tail Whip(status,PP), --, --
    idx = choose_move_index(moves, (), ())
    assert idx == 1


def test_active_slot_first_alive_and_whiteout():
    from tesserack.battle import active_slot
    fainted = Pokemon(species_id=4, level=10, current_hp=0, max_hp=20)
    alive = Pokemon(species_id=7, level=10, current_hp=5, max_hp=20)
    assert active_slot([fainted, alive]) == 1
    assert active_slot([fainted, fainted]) is None
    assert active_slot([]) is None


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            failed.append(name)
            print(f"  FAIL  {name}: {e}")
        except Exception as e:
            failed.append(name)
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - len(failed)}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
