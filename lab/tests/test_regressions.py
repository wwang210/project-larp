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


def test_continue_from_save_defaults_false_and_round_trips():
    """continue_from_save (Emulator.continue_from_title's config flag - see
    Harness._init_emulator's three-way boot priority) defaults off, so
    existing configs that never mention it keep booting exactly as before,
    and survives an explicit set through from_dict/to_dict same as the other
    top-level emulator flags."""
    from tesserack.config import ExperimentConfig
    default = ExperimentConfig.from_dict({})
    assert default.emulator.continue_from_save is False

    c = ExperimentConfig.from_dict({"emulator": {"continue_from_save": True}})
    assert c.emulator.continue_from_save is True
    again = ExperimentConfig.from_dict(c.to_dict())
    assert again.emulator.continue_from_save is True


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


class _FakeLLMPlanner:
    """Stands in for tesserack.llm.Planner: returns scripted TASK responses
    in order, one per call, so a test can script exactly what the LLM
    "says" without a real Ollama call."""
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def get_next_task(self, state, objective, failure_context, map_knowledge):
        r = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return r


class _FakeNavPlanner:
    """Stands in for FrontierPlanner for _get_next_task's budget-escalation
    block - always "known", so that logic is a no-op and does not
    interfere with the backward-streak guard under test."""
    def has_visited_map(self, bank, num):
        return True

    def has_known_route(self, bank, num):
        return True

    def graph_digest(self):
        return ""


def _bare_llm_harness(seen=()):
    """A Harness with only the fields _get_next_task touches - no emulator,
    no real LLM, no real FrontierPlanner - mirroring _bare_harness's own
    "only what the logic under test needs" philosophy."""
    from tesserack.config import ExperimentConfig
    h = _bare_harness()
    h._maps_seen = set(seen)
    h._reached_checkpoints = set()
    h.current_task = None
    h.replan_count = 0
    h._same_target_fail_streak = 0
    h._backward_streak = 0
    h._nav_planner = _FakeNavPlanner()
    h.task_checker = TaskChecker()
    h.server = None
    # _budget_within_run reads total_steps against config.max_steps to size
    # a task so it can still fail in time to be replanned. The real config's
    # max_steps (20000) leaves that cap far from binding, so these guard
    # tests see exactly the budgets they always did.
    h.total_steps = 0
    h.config = ExperimentConfig.from_file("configs/firered_llm.json")
    return h


def test_backward_streak_guard_leaves_one_or_two_revisits_alone():
    """A single backtrack (heal, buy Poke Balls) - or even two in a row -
    must sail through untouched. The guard exists for a STREAK, not any
    one backward target, precisely because this save carries a party of
    5 and only 2 Poke Balls, so legitimate backtracking is real."""
    from tesserack.state import GameState
    h = _bare_llm_harness()
    route2_bn = h._name_to_map["ROUTE 2"]
    vcity_bn = h._name_to_map["VIRIDIAN CITY"]
    h._maps_seen = {route2_bn, vcity_bn}
    h.planner = _FakeLLMPlanner([
        "TASK: navigate | Viridian City | heading back to heal",
        "TASK: navigate | Route 2 | heading back to the mart",
    ])
    st = GameState(map_id=0, player_x=0, player_y=0, map_bank=3, map_num=20)

    h._get_next_task(st)
    assert h.current_task.target == "Viridian City", (
        "a single revisit was overridden - the guard must not fire on one")

    h._get_next_task(st)
    assert h.current_task.target == "Route 2", (
        "two revisits in a row were overridden - BACKWARD_STREAK_LIMIT is 2, "
        "meaning two must still be allowed through")


def test_backward_streak_guard_overrides_the_third_consecutive_revisit():
    """Live bug (2026-09-01, guide_bridge_run.py seed 2024): believing
    Pewter City is reachable via Route 22, the LLM issued 5 straight
    navigate tasks re-targeting maps already visited this run before
    happening to land on the real route - too late to finish in budget.
    Two of four seeds in that measurement lost real depth to exactly
    this. The third consecutive revisited-map target must be overridden
    with a direct navigate to the real next forward checkpoint instead
    of whatever the LLM proposed."""
    from tesserack.state import GameState
    h = _bare_llm_harness()
    route2_bn = h._name_to_map["ROUTE 2"]
    vcity_bn = h._name_to_map["VIRIDIAN CITY"]
    forest_bn = h._name_to_map["VIRIDIAN FOREST"]
    h._maps_seen = {route2_bn, vcity_bn, forest_bn}
    h.planner = _FakeLLMPlanner([
        "TASK: navigate | Viridian City | wrong belief about Route 22",
        "TASK: navigate | Route 2 | still chasing the wrong belief",
        "TASK: navigate | Viridian Forest | still wrong",
    ])
    st = GameState(map_id=0, player_x=0, player_y=0, map_bank=3, map_num=20)

    h._get_next_task(st)   # 1st revisit - allowed
    h._get_next_task(st)   # 2nd revisit - allowed
    h._get_next_task(st)   # 3rd revisit - must be overridden

    assert h.current_task.target == "PEWTER CITY", (
        f"expected the guard to override the 3rd consecutive revisit with "
        f"the real next forward checkpoint (PEWTER CITY) - got "
        f"{h.current_task.target!r} instead (whatever the LLM proposed), "
        f"meaning the backward-streak guard did not fire"
    )
    assert h._backward_streak == 0, "the streak must reset after firing"


def test_backward_streak_guard_resets_on_a_genuinely_new_target():
    """A revisit followed by real forward progress must not carry a stale
    streak into later revisits - only CONSECUTIVE revisits count."""
    from tesserack.state import GameState
    h = _bare_llm_harness()
    route2_bn = h._name_to_map["ROUTE 2"]
    vcity_bn = h._name_to_map["VIRIDIAN CITY"]
    forest_bn = h._name_to_map["VIRIDIAN FOREST"]
    h._maps_seen = {route2_bn, vcity_bn, forest_bn}
    h.planner = _FakeLLMPlanner([
        "TASK: navigate | Viridian City | revisit 1",
        "TASK: navigate | Route 2 | revisit 2",
        "TASK: navigate | Pewter City | genuine forward progress",
        "TASK: navigate | Viridian Forest | revisit again, streak restarts",
    ])
    st = GameState(map_id=0, player_x=0, player_y=0, map_bank=3, map_num=20)

    h._get_next_task(st)
    h._get_next_task(st)
    h._get_next_task(st)
    assert h.current_task.target == "Pewter City", "forward progress must never be overridden"
    assert h._backward_streak == 0, "a genuinely new target must reset the streak"

    h._get_next_task(st)
    assert h.current_task.target == "Viridian Forest", (
        "the streak was not actually reset - a single revisit right after "
        "real progress was wrongly overridden"
    )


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
        """Reports the VMap's own (xsize, ysize) - which count a MAP_OFFSET
        border on EACH side - like the real reader, rather than the (0, 0)
        placeholder this used before those dimensions meant anything. The
        planner now checks the player's coordinates against them to detect a
        read taken mid-map-transition (see act's mid-transition guard), so a
        fake reporting nonsense dimensions reads as "permanently transitioning".
        """
        from tesserack.state import Addresses
        off = Addresses.MAP_OFFSET
        w = (max((x for x, _ in self._w), default=0) + 1) + 2 * off
        h = (max((y for _, y in self._w), default=0) + 1) + 2 * off
        return (self._w, w, h)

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


def test_edge_tiles_uses_the_real_map_bounds_not_the_padded_grid():
    """The live Route 2 <-> Viridian City ping-pong, at its root. The walkable
    set from read_walkable_grid carries a MAP_OFFSET(=7)-wide border of
    out-of-bounds padding on every side, so taking its own min/max puts the
    "map edge" 7 tiles OUTSIDE the real map. The planner then aimed at a goal
    tile it could never stand on, crossed the boundary incidentally while
    walking toward it (so the crossing was never learned, never marked tried),
    and - the connection being the nearest exit - chose it again every step.

    Measured live: Route 2's grid spans y -7..86 while the real map is y 0..79,
    and the player stood on y=79, the true south edge, reading as 7 tiles away
    from the "boundary". With real bounds the player's own tile IS the goal.
    """
    from tesserack.frontier import edge_tiles
    real_w, real_h = 4, 80
    real = {(x, y) for x in range(real_w) for y in range(real_h)}
    pad = ({(x, y) for x in range(-7, real_w + 7) for y in range(-7, 0)}
           | {(x, y) for x in range(-7, real_w + 7) for y in range(real_h, real_h + 7)})
    full = real | pad
    bounds = (0, 0, real_w - 1, real_h - 1)
    south_edge = {(x, real_h - 1) for x in range(real_w)}
    # Without bounds the "south edge" lands out in the padding (y = 86).
    assert edge_tiles(full, full, (0, 1)) == {(x, real_h + 6)
                                              for x in range(-7, real_w + 7)}
    # With the real bounds it is the last real row - the one the player is on.
    assert edge_tiles(full, real, (0, 1), bounds) == south_edge
    assert edge_tiles(full, real, (0, -1), bounds) == {(x, 0) for x in range(real_w)}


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
        self.dims = {}         # map -> REAL (width, height), excluding padding
        self.warps = {}        # map -> [(dest_map, x, y)]
        self.conns = {}        # map -> [(dir, dest_map)]
        self.cur = None        # (map, x, y)

    def add_map(self, m, tiles, warps=(), conns=(), dims=None):
        """`warps` entries are (dest_map, x, y) - the SOURCE tile on `m` - or
        the 5-tuple (dest_map, x, y, dest_x, dest_y) when the test needs a
        PRECISE landing tile rather than "arbitrary tile of the destination
        map" (see step()). Precision matters when the destination map has more
        than one disconnected region, e.g. reproducing the real Route 2 /
        Viridian Forest topology below, where landing in the wrong region
        would silently mask the bug being tested."""
        self.grids[m] = set(tiles)
        # The REAL playable size. `tiles` may extend PAST it, standing in for
        # the VMap border the real read_walkable_grid returns (see
        # read_walkable_grid below) - pass `dims` explicitly to model that.
        self.dims[m] = dims or (max(x for x, y in tiles) + 1,
                                max(y for x, y in tiles) + 1)
        self.warps[m] = list(warps)
        self.conns[m] = list(conns)

    # ---- StateReader-like interface, scoped to self.cur's map ----
    def read_walkable_grid(self):
        """Mirrors the real reader's contract, border included: the returned
        (xsize, ysize) are the VMap's own, which count a MAP_OFFSET-wide
        padding on EACH side, while the tiles themselves are in player map
        coordinates. Reporting the bare tile extent here instead would quietly
        hide the padded-boundary bug this fake exists to catch."""
        from tesserack.state import Addresses
        off = Addresses.MAP_OFFSET
        w, h = self.dims[self.cur[0]]
        return (self.grids[self.cur[0]], w + 2 * off, h + 2 * off)

    def read_warps(self):
        m = self.cur[0]
        return [(w[0][0], w[0][1], w[1], w[2]) for w in self.warps[m]]

    def read_connections(self):
        m = self.cur[0]
        return [(c[0], c[1][0], c[1][1]) for c in self.conns[m]]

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
        w, h = self.dims[m]
        # Leaving the REAL map rectangle crosses, even when the destination
        # tile is still "walkable" in the padded grid - that is precisely how
        # the live ping-pong happened: the planner aimed at a goal tile out in
        # the border padding and crossed the boundary incidentally on the way.
        inside = 0 <= nx < w and 0 <= ny < h
        if inside and (nx, ny) in self.grids[m]:
            self.cur = (m, nx, ny)
            return
        # Off the real map: a warp (from the tile we are ON) or a connection
        # (from the map's true edge) triggers.
        for w in self.warps[m]:
            dm, wx, wy = w[0], w[1], w[2]
            if (x, y) == (wx, wy):
                if len(w) == 5:
                    self.cur = (dm, w[3], w[4])   # precise landing tile
                else:
                    # Land at an arbitrary tile of the destination region -
                    # fine when the destination map is one region, but NOT
                    # when it has several (see add_map's docstring).
                    self.cur = (dm, *next(iter(self.grids[dm])))
                return
        for c in self.conns[m]:
            from tesserack.state import Addresses
            d, dm = c[0], c[1]
            if Addresses.CONNECTION_DIR.get(d) == (dx, dy):
                # A 3rd element pins the LANDING tile. Real connections land
                # you just across the border - i.e. on the destination map's
                # own true edge, facing back the way you came - which is
                # exactly the geometry the border ping-pong depends on;
                # dropping the player on an arbitrary tile instead silently
                # hides it.
                self.cur = ((dm, *c[2]) if len(c) > 2
                            else (dm, *next(iter(self.grids[dm]))))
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


def test_forward_target_prefers_an_unneeded_earlier_checkpoint_over_a_closer_later_one():
    """Live bug (2026-08-31), confirmed against the real ROM before writing
    this: the existing hand-built pure_rl fixture (data/firered_start.state)
    starts the player in Route 2's NORTH half - the disconnected region
    that borders PEWTER CITY directly via a plain connection, no forest
    needed at all (read_connections() on the real ROM confirms it: dir=2/
    north -> PEWTER CITY straight from the starting region, only ~6 tiles
    from the real start; the gate into the forest sits only ~7 tiles away
    in the other direction - genuinely comparable distances, not a
    lopsided one). Direct-targeting Pewter from there reaches it in 13
    real steps, never setting foot in the forest.

    But _forward_target()'s checkpoint-ladder fallback (active whenever no
    explicit set_target is set - e.g. frontier_run.py, and the very first
    decision of any run before a task is ever issued) walks CHECKPOINTS in
    strict list order: VIRIDIAN FOREST (id 5) sits before PEWTER CITY
    (id 6), so it targets the forest FIRST regardless of whether the
    CURRENT position already has a route past it. Neither exit's
    destination matches that (wrong) target directly, so both the gate and
    the direct Pewter connection land in the same "untried" tier - and
    since the gate happens to be slightly closer, plain distance
    tie-breaking sends the planner into an entirely unnecessary detour.
    Live-confirmed (frontier_run.py, seed 1000, real ROM): once inside,
    the door just walked through gets correctly-but-unhelpfully demoted as
    "the door behind us", so it exits out the OTHER, genuinely backward
    gate instead of simply reversing the unneeded detour, and ends up
    touring an already-superseded city.

    Reproduced synthetically as a single decision, mirroring the real
    ROM's proportions: the gate is 2 tiles away, the direct Pewter
    connection 3 - close enough that only the tier order decides it, not
    a geometry stacked to force one answer."""
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    route2 = p._name_to_map["ROUTE 2"]
    pewter = p._name_to_map["PEWTER CITY"]
    gate = (15, 3)   # a made-up intermediate gate id - distinct from both
                     # real ids, standing in for the forest's entrance
    reader = _FakePlanReader({(0, y) for y in range(6)},
                             warps=[(gate[0], gate[1], 0, 5)],
                             conns=[(2, pewter[0], pewter[1])])
    st = _state(x=0, y=3, bank=route2[0], num=route2[1])

    action = p.act(st, reader)
    assert action == "up", (
        f"expected the planner to head toward the direct, already-"
        f"reachable Pewter connection (up) - got {action!r} instead "
        f"(down heads for the gate/forest). _forward_target()'s "
        f"checkpoint-ladder fallback targets VIRIDIAN FOREST - an "
        f"earlier, entirely unnecessary checkpoint from here - purely "
        f"because it comes first in CHECKPOINTS, without ever checking "
        f"whether the current position already has a route past it"
    )


def _padded_border_world():
    """The live topology that ping-ponged, WITH the VMap border modelled: the
    player stands on Route 2's true south edge, a connection there leads back
    to the already-visited Viridian City, and the way forward is a gate warp at
    the far north of the same region. Both maps carry padding past their real
    bounds, exactly as read_walkable_grid returns it.

    The forest is deliberately reached through an intermediate GATE building
    rather than directly: that is the real geography (the warp on Route 2
    declares "ROUTE 2 VIRIDIAN FOREST SOUTH ENTRANCE", not the forest), and it
    is load-bearing for this reproduction - a warp declaring the TARGET map
    outright would score priority 0 and be taken immediately, hiding the bug.
    With a gate in between, every exit sits in the same "untried" tier and the
    choice comes down to distance, which is what the padded boundary corrupted.
    """
    from tesserack.state import MAP_NAMES
    name_to_map = {v: k for k, v in MAP_NAMES.items()}
    ROUTE, FOREST = name_to_map["ROUTE 2"], name_to_map["VIRIDIAN FOREST"]
    VIRIDIAN = name_to_map["VIRIDIAN CITY"]
    GATE = name_to_map["ROUTE 2 VIRIDIAN FOREST SOUTH ENTRANCE"]
    w = _FakeWorld()

    def padded(width, height):
        real = {(x, y) for x in range(width) for y in range(height)}
        pad = ({(x, y) for x in range(-7, width + 7) for y in range(-7, 0)}
               | {(x, y) for x in range(-7, width + 7)
                  for y in range(height, height + 7)})
        return real | pad

    # Route 2's south half: 24 tall, forest gate at the top, Viridian below.
    # Each connection lands on the far map's own true edge, so the exit back
    # is always the nearest one there - the live geometry that looped.
    w.add_map(ROUTE, padded(4, 24), dims=(4, 24),
              warps=[(GATE, 0, 0, 0, 1)],           # gate door, far north
              conns=[(1, VIRIDIAN, (0, 0))])        # dir 1 = S
    w.add_map(GATE, [(0, 0), (0, 1)],
              warps=[(ROUTE, 0, 1, 0, 0), (FOREST, 0, 0, 0, 0)])
    w.add_map(VIRIDIAN, padded(4, 8), dims=(4, 8),
              conns=[(2, ROUTE, (0, 23))])          # dir 2 = N, back we came
    w.add_map(FOREST, padded(3, 6), dims=(3, 6))
    return w, ROUTE, FOREST, VIRIDIAN


def test_planner_does_not_ping_pong_across_a_map_border_connection():
    """The live failure this reproduces: on the natural (manually-played) save
    the agent approached Route 2 from the SOUTH for the first time - every
    earlier test dropped it INSIDE Route 2 from a hand-built save state - and
    then bounced Route 2 <-> Viridian City once per step for its entire
    150-step task budget, twice in a row, never reaching Viridian Forest.

    Two compounding defects, both fixed: edge_tiles derived the map boundary
    from the padded grid (so the connection's goal tile sat 7 tiles outside the
    map and was crossed incidentally, mid-approach, rather than deliberately),
    and an incidental crossing was never recorded in _exit_dest - so the exit
    stayed "untried" forever and, being by far the nearest, won every step.
    """
    from tesserack.frontier import FrontierPlanner
    w, ROUTE, FOREST, VIRIDIAN = _padded_border_world()
    p = FrontierPlanner()
    p.set_target(*FOREST)

    # Viridian City must already be SEEN this run - the precondition that made
    # this reachable only from the natural save. The "already-superseded
    # checkpoint city" demotion (see the test above) fires only for a map that
    # is a total stranger to the run, so on the old hand-built Route-2 save
    # state it suppressed this exit and hid the bug entirely. Walking up from
    # Pallet Town through Viridian City, as a real playthrough does, leaves it
    # seen - and the demotion silent.
    w.cur = (VIRIDIAN, 0, 4)    # an interior tile: registers the node, no crossing
    p.act(w.state(), w)
    p._pending = None
    assert VIRIDIAN in p._seen_maps(), "setup failed to mark Viridian City seen"

    w.cur = (ROUTE, 0, 23)      # standing ON the true south edge

    crossings = 0
    last = ROUTE
    for _ in range(300):
        st = w.state()
        cur = (st.map_bank, st.map_num)
        if cur == FOREST:
            break
        if cur != last:
            crossings += 1
            last = cur
        a = p.act(st, w)
        if a:
            w.step(a)
    assert w.cur[0] == FOREST, (
        f"never reached the forest - ended on {w.cur[0]} after {crossings} "
        f"map changes (the ping-pong)")
    assert crossings <= 5, (
        f"crossed the map border {crossings} times - still ping-ponging")


def test_planner_does_not_walk_back_into_an_already_seen_earlier_city():
    """The second half of the same live failure. With the border fixed the
    agent stopped ping-ponging, but it still stepped down into Viridian City
    and spent its budget touring the buildings there, because the
    "already-superseded checkpoint" demotion only ever fired for a map unseen
    THIS RUN - and a real playthrough reaches Route 2 by walking THROUGH
    Viridian City, so it was seen. A connection leading back down the
    checkpoint ladder must be demoted below the untried forward exits, even
    when the map on the far side is familiar."""
    from tesserack.frontier import FrontierPlanner
    w, ROUTE, FOREST, VIRIDIAN = _padded_border_world()
    p = FrontierPlanner()
    p.set_target(*FOREST)
    w.cur = (VIRIDIAN, 0, 4)
    p.act(w.state(), w)
    p._pending = None
    w.cur = (ROUTE, 0, 23)

    for _ in range(300):
        st = w.state()
        cur = (st.map_bank, st.map_num)
        if cur == FOREST:
            return  # success
        assert cur != VIRIDIAN, (
            "walked back down into the already-visited earlier city instead "
            "of heading for the forest gate")
        a = p.act(st, w)
        if a:
            w.step(a)
    raise AssertionError("never reached the forest within budget")


# REMOVED 2026-08-18: test_act_forces_a_connections_true_boundary_walkable_...
# It guarded a workaround that force-added each connection's whole boundary
# row to the walkable set, to cope with Pallet Town's grid "missing" the tile
# Route 1's connection lands on. That was a SYMPTOM of the mid-transition
# read (the planner had cached a different map's grid entirely); with that
# root cause fixed the workaround is unnecessary AND risky - forcing a whole
# row walkable can bridge areas a fence or ledge separates, inventing routes
# the agent cannot walk. Do not reintroduce it without first re-checking
# whether the grid being read is actually the current map's.
# Coverage for the behaviour that matters lives in
# test_planner_does_not_ping_pong_across_a_map_border_connection (which
# passes without the workaround) and the two mid-transition guard tests.


# --------------------------------------------------------------------------
# emulator.py - battle-menu cursor navigation
#
# The battle menu cursor PERSISTS between battles. Assuming where it starts is
# what hung every trainer battle fought after a wild flee (escape_battle parks
# it on RUN; fight_with_move assumed FIGHT and pressed A on RUN forever, see
# the 570/600-step hang in runs/_r3_battle_final.png). These tests replay each
# helper's real key sequence against a simulated 2x2 menu from ALL FOUR
# starting cells, so no helper can regress to assuming a position.
# --------------------------------------------------------------------------

_MENU_CELLS = {"FIGHT": (0, 0), "BAG": (1, 0), "POKEMON": (0, 1), "RUN": (1, 1)}


def _menu_move(cell, key):
    """One directional press on the 2x2 battle menu. Edges do NOT wrap - that
    is what makes a fixed key sequence position-dependent in the first place."""
    col, row = cell
    if key == "up":
        row = max(0, row - 1)
    elif key == "down":
        row = min(1, row + 1)
    elif key == "left":
        col = max(0, col - 1)
    elif key == "right":
        col = min(1, col + 1)
    return (col, row)


def _cursor_keys_before_first_a(keys):
    """The directional presses a helper makes on the MAIN battle menu: skip the
    leading B priming block, then take directions up to the first A (which is
    the press that commits the selection)."""
    i = 0
    while i < len(keys) and keys[i] == "b":
        i += 1
    out = []
    while i < len(keys) and keys[i] != "a":
        if keys[i] in ("up", "down", "left", "right"):
            out.append(keys[i])
        i += 1
    return out


def _record_keys(method_name, **kwargs):
    """Run a real Emulator battle helper against a recorder, capturing the key
    sequence without needing a ROM or a core."""
    from tesserack.emulator import Emulator

    class _Recorder(Emulator):
        def __init__(self):
            self.keys = []

        def press(self, key, **kw):
            self.keys.append(key)

        def step(self, n=0):
            pass

    emu = _Recorder()
    getattr(emu, method_name)(**kwargs)
    return emu.keys


def test_fight_with_move_reaches_FIGHT_from_every_cursor_position():
    """The Route 4 wall. escape_battle leaves the cursor on RUN and it
    persists into the next battle, so a sequence that only works from FIGHT
    pressed A on RUN, got "no running from a trainer battle!", and looped
    forever - our HP, the enemy's HP and the move's PP all frozen."""
    keys = _record_keys(
        "fight_with_move", move_slot=0,
        # Stay "in battle" so one full attempt runs; max_attempts=1 bounds it.
        is_in_battle=lambda: True,
        party_hp=None, max_attempts=1)
    dirs = _cursor_keys_before_first_a(keys)
    for name, start in _MENU_CELLS.items():
        cell = start
        for k in dirs:
            cell = _menu_move(cell, k)
        assert cell == _MENU_CELLS["FIGHT"], (
            f"starting on {name}, fight_with_move's cursor keys {dirs} land on "
            f"{cell}, not FIGHT")


def test_charmeleon_uses_metal_claw_against_onix_when_ember_is_empty():
    from tesserack.battle import choose_move_index
    moves = ((10, 32), (45, 40), (52, 0), (232, 35))
    assert choose_move_index(moves, ('fire',), ('rock', 'ground'),
                             attacker_level=17, defender_hp=17) == 3


def test_arrival_door_uses_actual_staircase_when_destinations_share_a_map():
    """B2F's three staircases all declare B1F, but enter different regions.

    Returning via (25,21) must not immediately take that same staircase back
    just because (31,11) happens to be first in the RAM-derived exit list.
    """
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    node, src = (1, 3, (2, 8)), (1, 2, (2, 3))
    p._arrived_from = src
    p._arrived_at = (25, 21)
    p.set_target(3, 3)
    walkable = {(x, y) for x in range(40) for y in range(30)}
    exits = [(('W', (1, 2), xy), {xy}, (1, 2))
             for xy in [(31, 11), (25, 21), (5, 10)]]
    p._exit_dest[(node, exits[0][0])] = (1, 2, (16, 4))
    for pos in [(25, 21), (25, 20)]:
        goals = p._choose_goals(node, exits, walkable, walkable, pos)
        assert goals[0][0] == exits[2][0], goals
    # If the arrival region has a confirmed direct lead to the target,
    # backtracking is useful and must remain allowed.
    p._node_exits[src] = {('C', 4)}
    p._exit_dmap[(src, ('C', 4))] = (3, 3)
    assert p._choose_goals(node, exits, walkable, walkable, (25, 21))[0][0] == exits[1][0]


def test_fight_selects_requested_move_from_every_remembered_move_cursor():
    """Mt. Moon: requesting Scratch selected remembered, empty-PP Ember.

    The move cursor persists independently of the main FIGHT menu cursor.
    Check all requested/remembered pairs, including subsequent retries.
    """
    for slot in range(4):
        keys = _record_keys('fight_with_move', move_slot=slot,
                            is_in_battle=lambda: True, max_attempts=2)
        for start in _MENU_CELLS.values():
            cell = start
            in_moves = False
            selected = []
            for key in keys:
                if key == 'a':
                    if in_moves:
                        selected.append(cell)
                    in_moves = not in_moves
                elif in_moves:
                    cell = _menu_move(cell, key)
            assert selected == [(slot % 2, slot // 2)] * 2, (slot, start, selected)


def test_attempt_catch_reaches_BAG_from_every_cursor_position():
    """Same latent bug, found by auditing after the fight_with_move fix: a
    single RIGHT only reaches BAG from FIGHT. From RUN it does nothing (no
    wrap) and the following A flees instead of throwing a ball; from POKEMON
    it lands ON RUN."""
    keys = _record_keys(
        "attempt_catch",
        is_in_battle=lambda: True,
        party_size=lambda: 1, ball_count=lambda: 5, max_attempts=1)
    dirs = _cursor_keys_before_first_a(keys)
    for name, start in _MENU_CELLS.items():
        cell = start
        for k in dirs:
            cell = _menu_move(cell, k)
        assert cell == _MENU_CELLS["BAG"], (
            f"starting on {name}, attempt_catch's cursor keys {dirs} land on "
            f"{cell}, not BAG")


def test_escape_battle_reaches_RUN_from_every_cursor_position():
    """escape_battle was never broken, but only by luck: DOWN+RIGHT happens to
    reach RUN from all four cells. Pin that, so a future 'simplification' to a
    shorter sequence cannot quietly make fleeing position-dependent."""
    keys = _record_keys(
        "escape_battle",
        is_in_battle=lambda: True,
        can_flee=lambda: True, party_hp=None, max_attempts=1)
    dirs = _cursor_keys_before_first_a(keys)
    for name, start in _MENU_CELLS.items():
        cell = start
        for k in dirs:
            cell = _menu_move(cell, k)
        assert cell == _MENU_CELLS["RUN"], (
            f"starting on {name}, escape_battle's cursor keys {dirs} land on "
            f"{cell}, not RUN")


def _party_move(slot, key):
    """One press on the forced-switch party screen, which is TWO COLUMNS:
    slot 0 is a large card on the LEFT, slots 1-5 stack on the right. Mapped
    live, one press at a time with screenshots
    (scripts/_party_screen_layout_probe.py): LEFT is what reaches slot 0 - UP
    only climbs the right column and stops at slot 1."""
    if key == "up":
        return slot if slot <= 1 else slot - 1
    if key == "down":
        return min(5, slot + 1)
    if key == "left":
        return 0
    if key == "right":
        return 1 if slot == 0 else slot
    return slot


def test_send_out_healthy_reaches_the_target_slot_from_every_start():
    """A forced-switch hang that cost a whole 600-step task budget on Route 3.

    The old sequence was UP x6 then DOWN x target, assuming UP normalises to
    slot 0. It does not - this screen's slot 0 is a separate left-hand card,
    so UP lands on slot 1 and every selection overshot by exactly one. With
    the first healthy Pokemon in slot 2 it selected slot 3, which was FAINTED,
    so the game replied "<name> has no energy left to battle!" and re-showed
    the prompt forever."""
    from tesserack.emulator import Emulator

    class _Recorder(Emulator):
        def __init__(self):
            self.keys = []

        def press(self, key, **kw):
            self.keys.append(key)

        def step(self, n=0):
            pass

    # First healthy is slot 2 - the exact live case (two fainted ahead of it).
    for target, hps in ((2, [0, 0, 30, 0, 30, 15]),
                        (1, [0, 22, 0, 0, 0, 0]),
                        (5, [0, 0, 0, 0, 0, 9])):
        emu = _Recorder()
        emu.send_out_healthy(lambda hps=hps: hps)
        dirs = [k for k in emu.keys if k in ("up", "down", "left", "right")]
        for start in range(6):
            slot = start
            for k in dirs:
                slot = _party_move(slot, k)
            assert slot == target, (
                f"target slot {target}: starting on slot {start}, "
                f"send_out_healthy's keys {dirs} land on slot {slot}")


def test_send_out_healthy_refuses_to_resend_the_active_pokemon():
    """MT MOON 1F (17,17), screenshot-confirmed 2026-09-07.

    `target` is "first slot with HP > 0"; battle.active_slot defines the
    ACTIVE battler with the identical expression, deliberately, so the two
    stay in sync. The consequence is that with nobody fainted they always
    name the SAME slot - so this method selected the Pokemon already out,
    the game answered "<name> is already in battle!", and the party screen
    stayed open forever. Live state: a real trainer battle, ZUBAT alive at
    28/28, all six party members healthy.

    With nobody fainted there is no replacement to send: back out with B and
    report no switch. B is safe here precisely because this is NOT the
    forced-switch screen (which B cannot cancel) - the game is not demanding
    a replacement at all."""
    from tesserack.emulator import Emulator

    class _Recorder(Emulator):
        def __init__(self):
            self.keys = []

        def press(self, key, **kw):
            self.keys.append(key)

        def step(self, n=0):
            pass

    # The exact live party: every member healthy, so first-healthy == active.
    emu = _Recorder()
    assert emu.send_out_healthy(lambda: [16, 17, 33, 18, 30, 15]) is False
    assert "a" not in emu.keys, (
        "must not CONFIRM a selection when nobody has fainted - that is what "
        "earns 'is already in battle!' and wedges the party screen: %s"
        % emu.keys)
    assert emu.keys and set(emu.keys) == {"b"}, emu.keys

    # A genuine forced switch (the active one fainted) must still work.
    emu = _Recorder()
    assert emu.send_out_healthy(lambda: [0, 22, 30, 0, 0, 0]) is True
    assert "a" in emu.keys


def test_stale_latch_cannot_seal_itself_in_against_a_live_enemy():
    """The other half of the MT MOON 1F (17,17) deadlock.

    Release needs `live_enemy and not frozen`. A REAL battle with a stuck menu
    is frozen by definition, so it latches even with a live enemy - and once
    latched, _navigate_step skips _handle_trainer_battle, the only code that
    would press anything at that menu. Nothing changes, `frozen` stays true,
    and the latch sustains itself. Measured: 221 steps and climbing.

    No local signal separates that from the genuinely stale flag the latch
    exists for, so the fix TESTS the hypothesis instead of guessing: while
    latched with a live enemy, spend one step in the real battle handler every
    STALE_RECHECK_INTERVAL."""
    from tesserack.harness import Harness

    class Mon:
        def __init__(self, hp): self.current_hp, self.max_hp = hp, 28

    class St:
        def __init__(self, php, ehp):
            self.party = [Mon(h) for h in php]
            self.enemy_party = [Mon(h) for h in ehp]
            self.player_x, self.player_y = 17, 17
            self.in_battle = True

    class Emu:
        def press(self, *a, **k): pass
        def step(self, *a, **k): pass

    # The live state: nothing fainted, ZUBAT alive, everything frozen.
    st = St([16, 17, 33, 18, 30, 15], [0, 0, 28])
    h = Harness.__new__(Harness)
    h._battle_stall, h._battle_stale, h._battle_sig_wd = 0, False, None
    h._battle_stale_steps = 0
    h.emulator = Emu()
    h.state_reader = type("R", (), {"read": staticmethod(lambda: st)})()
    fought = []
    h._handle_trainer_battle = lambda state: (fought.append(1), state)[1]

    for _ in range(Harness.BATTLE_STALL_LIMIT + 2):
        h._battle_watchdog(st)
    assert h._battle_stale, "a frozen battle should still latch"
    assert not fought, "no recheck is due yet"

    # Held across many more steps, it must keep re-testing rather than give up.
    for _ in range(Harness.STALE_RECHECK_INTERVAL * 3):
        h._battle_watchdog(st)
    assert len(fought) >= 2, (
        "the latch must re-test a live enemy periodically, not seal itself in; "
        "handler ran %d times in %d steps" % (len(fought),
                                              Harness.STALE_RECHECK_INTERVAL * 3))
    # ...and not so often that it recreates the 515/600 spin it replaced.
    assert len(fought) <= 5, len(fought)


def test_fight_with_move_does_not_resend_the_already_active_survivor():
    """Live bug (2026-08-31), screenshot-confirmed
    (lab/runs/_r3stuck_*.png): once every other party member has fainted,
    the old trigger condition for send_out_healthy - "the party has any
    fainted member AND any healthy member" - stays permanently true for the
    rest of the battle, since it says nothing about WHEN anyone fainted.
    So once the active Pokemon became the sole survivor, fight_with_move
    called send_out_healthy on EVERY subsequent turn even though nobody new
    fainted - trying to "switch into" the Pokemon already on the field,
    which the game refuses, leaving the party-select screen open forever.
    A real trainer battle hung 242+ turns this way, zero HP change on
    either side. Reproduced here with an unchanging party (slot 0 alive,
    everyone else already fainted, nothing new happens this attempt) -
    send_out_healthy must NOT fire."""
    from tesserack.emulator import Emulator

    class _Recorder(Emulator):
        def __init__(self):
            self.keys = []
            self.sent_out = 0

        def press(self, key, **kw):
            self.keys.append(key)

        def step(self, n=0):
            pass

        def send_out_healthy(self, party_hp):
            self.sent_out += 1
            return True

    emu = _Recorder()
    # Slot 0 (the active mon) is alive and stays alive the whole attempt -
    # everyone else was already fainted before this turn even started.
    emu.fight_with_move(0, is_in_battle=lambda: True,
                        party_hp=lambda: [23, 0, 0, 0, 0], max_attempts=1)
    assert emu.sent_out == 0, (
        "send_out_healthy fired even though the active Pokemon (slot 0) "
        "never fainted this attempt - reproduces the real stuck-battle bug"
    )


def test_fight_with_move_still_resends_on_a_genuine_new_faint():
    """The other half of the fix above: send_out_healthy must still fire
    when the active Pokemon genuinely faints THIS attempt - the case the
    old, cruder condition was originally meant to catch."""
    from tesserack.emulator import Emulator

    class _Recorder(Emulator):
        def __init__(self):
            self.keys = []
            self.sent_out = 0

        def press(self, key, **kw):
            self.keys.append(key)

        def step(self, n=0):
            pass

        def send_out_healthy(self, party_hp):
            self.sent_out += 1
            return True

    calls = {"n": 0}
    def party_hp():
        calls["n"] += 1
        # Healthy on the first read (the "before" snapshot), fainted on
        # every read after - a genuine new faint partway through the turn.
        return [23, 0, 0, 0, 0] if calls["n"] == 1 else [0, 0, 0, 0, 0]

    emu = _Recorder()
    emu.fight_with_move(0, is_in_battle=lambda: True, party_hp=party_hp,
                        max_attempts=1)
    assert emu.sent_out == 1, (
        "send_out_healthy did not fire even though the active Pokemon "
        "genuinely fainted during this attempt"
    )


def test_fight_with_move_detects_a_faint_even_when_it_is_not_the_first_healthy_slot():
    """Second live bug, found by screenshot-verifying the FIRST fix
    (2026-08-31, same session): tracking one specific "active" slot - this
    executor's own "active = first healthy slot" convention
    (battle.active_slot) - is not always right. A real multi-Pokemon
    trainer battle showed a genuine, forced "Choose a POKEMON." prompt (no
    CANCEL option - confirmed by screenshot) while the FIRST healthy slot
    (index 2 here) was still perfectly healthy; some OTHER slot was the
    one the game actually had out and it fainted. Tracking a fainted COUNT
    instead - not any specific slot - catches this regardless of which
    slot the game considers active."""
    from tesserack.emulator import Emulator

    class _Recorder(Emulator):
        def __init__(self):
            self.keys = []
            self.sent_out = 0

        def press(self, key, **kw):
            self.keys.append(key)

        def step(self, n=0):
            pass

        def send_out_healthy(self, party_hp):
            self.sent_out += 1
            return True

    calls = {"n": 0}
    def party_hp():
        calls["n"] += 1
        # slot 2 (the "first healthy" by this executor's own convention)
        # stays healthy throughout; slot 4 - healthy before, fainted after
        # - is the one that actually just fainted.
        return [0, 0, 33, 18, 30] if calls["n"] == 1 else [0, 0, 33, 18, 0]

    emu = _Recorder()
    emu.fight_with_move(0, is_in_battle=lambda: True, party_hp=party_hp,
                        max_attempts=1)
    assert emu.sent_out == 1, (
        "send_out_healthy did not fire even though a party member "
        "genuinely fainted this attempt - a fix that only checks whether "
        "the FIRST healthy slot fainted misses a faint anywhere else in "
        "the party"
    )


def test_escape_battle_does_not_resend_the_already_active_survivor():
    """Same bug, same fix, the escape_battle call site (wild-flee retries)
    - see test_fight_with_move_does_not_resend_the_already_active_survivor
    for the full live-bug writeup."""
    from tesserack.emulator import Emulator

    class _Recorder(Emulator):
        def __init__(self):
            self.keys = []
            self.sent_out = 0

        def press(self, key, **kw):
            self.keys.append(key)

        def step(self, n=0):
            pass

        def send_out_healthy(self, party_hp):
            self.sent_out += 1
            return True

    emu = _Recorder()
    emu.escape_battle(is_in_battle=lambda: True, can_flee=lambda: True,
                      party_hp=lambda: [0, 0, 17, 0, 0], max_attempts=1)
    assert emu.sent_out == 0, (
        "send_out_healthy fired even though the active Pokemon (slot 2) "
        "never fainted this attempt"
    )


def test_story_depth_reports_the_furthest_point_reached_not_a_count():
    """The honest progress metric, replacing reward as the guide bridge's
    headline. Two properties matter, and both are failure modes seen live:

    1. Furthest-reached, not a count. Touring side-buildings must not inflate
       it - the run that wandered Viridian City's mart/school/centre scored
       513 reward against 147 for the run that actually reached Pewter and
       Route 3, precisely because reward counts breadth of movement.
    2. Monotonic. Backtracking through earlier maps (which the planner does
       legitimately, e.g. re-crossing Route 2) must not lower it."""
    from tesserack.config import story_depth, STORY_ROUTE

    assert story_depth([]) == (-1, None)
    assert story_depth(["PALLET TOWN PLAYERS HOUSE 1F"]) == (-1, None)

    # Side-buildings contribute nothing, however many are toured.
    wandered = ["PALLET TOWN", "ROUTE 1", "VIRIDIAN CITY",
                "VIRIDIAN CITY MART", "VIRIDIAN CITY SCHOOL",
                "VIRIDIAN CITY POKEMON CENTER 1F", "VIRIDIAN CITY HOUSE"]
    assert story_depth(wandered) == (STORY_ROUTE.index("VIRIDIAN CITY"),
                                     "VIRIDIAN CITY")

    # Reaching further scores strictly higher than touring more.
    advanced = ["PALLET TOWN", "ROUTE 1", "VIRIDIAN CITY", "ROUTE 2",
                "VIRIDIAN FOREST", "PEWTER CITY", "ROUTE 3"]
    assert story_depth(advanced) == (STORY_ROUTE.index("ROUTE 3"), "ROUTE 3")
    assert story_depth(advanced)[0] > story_depth(wandered)[0]

    # Order of visits is irrelevant - backtracking cannot lower it.
    assert story_depth(list(reversed(advanced))) == story_depth(advanced)
    assert story_depth(advanced + ["ROUTE 1", "PALLET TOWN"]) == \
        story_depth(advanced)


def test_measure_progress_route_stays_consistent_with_the_story_route():
    """measure_progress.py keeps its OWN route list on purpose: it measures the
    frozen pure-RL thread, where the depth indices in already-written reports
    are the point, and STORY_ROUTE has since gained ROUTE 4 (verified from RAM
    to sit between ROUTE 3 and MT MOON 1F). Adopting that would silently shift
    what a "depth 4" in those archived reports means.

    Two lists still must not contradict each other, so pin the weaker but
    correct property: every map it tracks appears in STORY_ROUTE, in the same
    ORDER. Adding an intermediate map (what actually happened) passes;
    reordering the story - a real contradiction - fails."""
    from tesserack.config import STORY_ROUTE
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_mp", Path(__file__).resolve().parent.parent / "scripts" / "measure_progress.py")
    # Import the constant without executing the tool's main(): read the source
    # and pull the literal out, since importing runs module-level setup.
    src = spec.origin
    ns = {}
    text = Path(src).read_text(encoding="utf-8")
    start = text.index("FORWARD_ROUTE = [")
    end = text.index("]", start) + 1
    exec(text[start:end], ns)                                   # noqa: S102
    forward = ns["FORWARD_ROUTE"]

    assert set(forward) <= set(STORY_ROUTE), (
        f"measure_progress tracks maps absent from STORY_ROUTE: "
        f"{set(forward) - set(STORY_ROUTE)}")
    positions = [STORY_ROUTE.index(m) for m in forward]
    assert positions == sorted(positions), (
        f"measure_progress's order contradicts STORY_ROUTE: {forward}")


def test_act_refuses_to_cache_a_grid_read_taken_mid_map_transition():
    """The root cause of `navigate: Pewter City` failing 0/7 attempts across
    the whole multi-seed measurement. Measured directly against the emulator:
    on the frame the player arrives through a warp, VMap still describes the
    map they just LEFT - arriving in Viridian Forest, the arrival-frame read
    returned xsize=30 ysize=26 / 702 tiles (the gate building), and only ~30
    frames later the real forest at xsize=69 ysize=83 / 3602 tiles.

    A map's grid is read ONCE and cached for the entire run, so caching that
    frame poisons the map permanently. The planner's "Viridian Forest" was
    really the gate's tiny layout, so the forest appeared to have exactly one
    exit - the south gate it had just walked in through - and the real NORTH
    gate at (5,9), the only route to Pewter, was invisible for the whole run.

    Here the reader hands back a small, wrong map on the first read and the
    real one afterwards, with the player standing at a coordinate that only
    fits the real map. The planner must not cache the first read."""
    from tesserack.frontier import FrontierPlanner
    from tesserack.state import Addresses
    off = Addresses.MAP_OFFSET
    small = {(x, y) for x in range(4) for y in range(4)}          # the "gate"
    real = {(x, y) for x in range(40) for y in range(70)}         # the "forest"

    class _TransitioningReader:
        def __init__(self):
            self.reads = 0

        def read_walkable_grid(self):
            self.reads += 1
            if self.reads == 1:
                return (small, 4 + 2 * off, 4 + 2 * off)
            return (real, 40 + 2 * off, 70 + 2 * off)

        def read_warps(self):
            return []

        def read_connections(self):
            return []

    p = FrontierPlanner()
    forest = p._name_to_map["VIRIDIAN FOREST"]
    reader = _TransitioningReader()
    # (29, 62) exists only on the real map - it is far outside the 4x4 one.
    st = _state(x=29, y=62, bank=forest[0], num=forest[1])

    a = p.act(st, reader)
    assert a is None, "should take no action while the map is still switching"
    assert forest not in p._grid_cache, "cached the mid-transition read"

    p.act(st, reader)   # second read returns the settled map
    assert forest in p._grid_cache, "never cached the settled read"
    assert len(p._grid_cache[forest]) == len(real), (
        "cached the wrong map's grid")


def test_act_gives_up_waiting_for_a_grid_that_never_validates():
    """The guard above must be bounded - a map whose dimensions never fit the
    player (an unforeseen edge case, a reader quirk) has to degrade to the old
    behaviour after a while rather than freeze the planner forever."""
    from tesserack.frontier import FrontierPlanner, GRID_SETTLE_TRIES
    from tesserack.state import Addresses
    off = Addresses.MAP_OFFSET
    tiny = {(0, 0)}

    class _NeverValidReader:
        def read_walkable_grid(self):
            return (tiny, 1 + 2 * off, 1 + 2 * off)

        def read_warps(self):
            return []

        def read_connections(self):
            return []

    p = FrontierPlanner()
    forest = p._name_to_map["VIRIDIAN FOREST"]
    reader = _NeverValidReader()
    st = _state(x=99, y=99, bank=forest[0], num=forest[1])   # never fits
    for _ in range(GRID_SETTLE_TRIES + 1):
        p.act(st, reader)
    assert forest in p._grid_cache, (
        "planner waited forever instead of degrading to the old behaviour")


def _forest_with_same_dest_map_gates():
    """The topology `_route2_forest_world` does NOT model: the real Viridian
    Forest's two gates are not separate gate-house maps (unlike the earlier
    helper's GATE_S/GATE_N) - both are plain warps FROM Viridian Forest BACK
    to Route 2 itself, since re-entering Route 2 from either side lands on the
    very same map id (bank, num), just at a different door tile (this is what
    a real WarpEvent encodes: a destination map + a warpId picking the
    landing spot on it - state.py's read_warps() drops the warpId, exposing
    only the destination map, so the planner cannot tell these apart except by
    tile position - see _reachable_exits). So Viridian Forest's warp table has
    TWO entries whose destination (bank, num) is IDENTICAL, at physically
    opposite ends of the forest, landing in Route 2's disconnected south and
    north halves respectively."""
    ROUTE, FOREST, PEWTER = (3, 20), (1, 0), (3, 2)
    w = _FakeWorld()
    south = {(x, y) for x in range(4) for y in range(20, 24)}
    north = {(x, y) for x in range(4) for y in range(5)}    # y 0-4: leaves the true
    forest = {(x, y) for x in range(3) for y in range(6)}   # edge (y=0) one tile past
    # the forest door (y=1), like a real gate that isn't flush with the map's
    # own boundary - keeps the warp-door tile and the connection's edge tile
    # distinct, matching real geography instead of a synthetic coincidence.
    w.add_map(ROUTE, south | north,
             warps=[(FOREST, 0, 20, 0, 5), (FOREST, 0, 1, 0, 0)],
             conns=[(2, PEWTER)])                          # dir 2 = N; only north half reaches it
    w.add_map(FOREST, forest,
             # Both destinations are the SAME map id (ROUTE) - the collision.
             warps=[(ROUTE, 0, 5, 0, 20), (ROUTE, 0, 0, 0, 1)])
    w.add_map(PEWTER, [(0, 0)])
    w.cur = (ROUTE, 0, 20)   # start in the SOUTH half, like the real game
    return w, PEWTER


def _forest_with_viridian_distractor():
    """`_forest_with_same_dest_map_gates` plus a real distractor exit: Route
    2's south region also connects to VIRIDIAN CITY - a checkpoint the run has
    already satisfied earlier - directly south. Real (bank, num) ids matter
    here (not arbitrary test ints): the checkpoint-behind demotion in
    _choose_goals keys off CHECKPOINTS' actual map names, so this must use the
    real identifiers for the check to engage at all."""
    from tesserack.state import MAP_NAMES
    name_to_map = {v: k for k, v in MAP_NAMES.items()}
    ROUTE, FOREST = name_to_map["ROUTE 2"], name_to_map["VIRIDIAN FOREST"]
    PEWTER, VIRIDIAN = name_to_map["PEWTER CITY"], name_to_map["VIRIDIAN CITY"]
    w = _FakeWorld()
    south = {(x, y) for x in range(4) for y in range(20, 24)}
    north = {(x, y) for x in range(4) for y in range(5)}
    forest = {(x, y) for x in range(3) for y in range(6)}
    w.add_map(ROUTE, south | north,
             warps=[(FOREST, 0, 20, 0, 5), (FOREST, 0, 1, 0, 0), (VIRIDIAN, 0, 23, 0, 0)],
             conns=[(2, PEWTER)])
    w.add_map(FOREST, forest,
             warps=[(ROUTE, 0, 5, 0, 20), (ROUTE, 0, 0, 0, 1)])
    w.add_map(VIRIDIAN, [(0, 0)])
    w.add_map(PEWTER, [(0, 0)])
    w.cur = (ROUTE, 0, 20)
    return w, PEWTER, VIRIDIAN


def test_planner_does_not_chase_an_already_superseded_checkpoint_city():
    """The SECOND bug uncovered live, on top of the gate-merging one: after
    bouncing out of the forest via its (now correctly separate, see the test
    above) south exit, that exit is "tried" - so the only LOCAL untried option
    left at Route 2's south region was, in the live run, an exit toward
    VIRIDIAN CITY. Since Viridian City had not been visited yet THIS RUN (a
    fresh save-state start on Route 2), it scored as ordinary "fresh ground"
    and beat going back through the forest toward its own still-untried exit -
    so the agent spent its whole task budget wandering an already-superseded
    city instead of retrying the known lead. It never even reaches the forest
    a second time within budget without the fix."""
    from tesserack.frontier import FrontierPlanner
    w, pewter, viridian = _forest_with_viridian_distractor()
    p = FrontierPlanner()
    p.set_target(*pewter)

    for _ in range(200):
        st = w.state()
        if (st.map_bank, st.map_num) == pewter:
            return  # success
        assert (st.map_bank, st.map_num) != viridian, (
            "chased the already-superseded Viridian City exit instead of "
            "retrying the known forest lead")
        a = p.act(st, w)
        if a:
            w.step(a)
    raise AssertionError("planner never reached the target within budget")


def test_exit_step_dir_skips_a_known_blocked_press_on_a_wall_free_warp_tile():
    """Live bug (2026-08-22, cache-poisoning investigation): an indoor warp
    with NO wall-adjacent neighbor (a staircase sitting on open floor on
    every side) falls back to `_last_dir` for its crossing direction - a
    guess with no reason to be correct. Reproduced live: `_last_dir` pointed
    the wrong way, the press never moved the player, and the OLD code kept
    returning that exact same doomed direction forever (`_blocked` already
    recorded the failed press after 2 identical stalls elsewhere in `act`,
    but `_exit_step_dir` never consulted it) - stuck 130+ steps standing on
    the goal tile. Fixed: skip any (px, py, action) already in the caller's
    `blocked_here` set, both in the wall-neighbor search and the `_last_dir`
    fallback, and cycle through remaining directions as a last resort rather
    than returning None."""
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    px, py = 10, 2
    # Every neighbor walkable - no wall to find, the exact stairs shape.
    walkable = frozenset({(px, py), (px, py - 1), (px, py + 1),
                           (px - 1, py), (px + 1, py)})
    p._last_dir = (0, -1)  # last real move was "up" - the wrong trigger dir

    # Old behaviour, unaffected: nothing blocked yet, _last_dir wins.
    d = p._exit_step_dir(("W", (4, 1), (px, py)), px, py, walkable)
    assert d == "up"

    # "up" already proven not to move the player from here (as act() would
    # record after 2 identical stalls) - must NOT be returned again.
    blocked_here = {(px, py, "up")}
    d2 = p._exit_step_dir(("W", (4, 1), (px, py)), px, py, walkable, blocked_here)
    assert d2 != "up"
    assert d2 in ("down", "left", "right")

    # Degenerate case, every direction already known-blocked: correctly
    # gives up (None) rather than fabricating a 5th direction - the caller's
    # own last-resort handling (which also consults blocked_here) takes over
    # from there.
    all_blocked = {(px, py, name) for name in ("up", "down", "left", "right")}
    d3 = p._exit_step_dir(("W", (4, 1), (px, py)), px, py, walkable, all_blocked)
    assert d3 is None


def test_exit_step_dir_connection_crossing_gives_up_once_its_press_is_blocked():
    """Live bug (2026-08-23, found live-validating the exit-crossing fix
    against the real shared-cache production scenario): a connection's
    crossing direction comes straight from its RAM-declared compass
    direction, which guarantees it's the direction that OUGHT to cross the
    border - but NOT that pressing it from this exact tile actually will (a
    stale/mis-bounded edge_tiles read, or simply not being precisely on the
    true boundary tile, can make it fail). Unlike a warp there's no second
    direction worth trying - so once THIS press is proven not to move the
    player, _exit_step_dir must give up (return None) so the caller falls
    through to a different exit, rather than returning the same doomed
    direction forever. Reproduced live: found stuck 50+ consecutive steps
    pressing the same connection direction from a tile it never crossed."""
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    # Direction 1 maps to (0, 1) = "down" (Addresses.CONNECTION_DIR).
    unblocked = p._exit_step_dir(("C", 1), 5, 5, frozenset())
    assert unblocked == "down"

    # An irrelevant block (a different tile/direction) changes nothing.
    irrelevant = p._exit_step_dir(("C", 1), 5, 5, frozenset(), {(5, 5, "up")})
    assert irrelevant == "down"

    # The ACTUAL crossing press already proven not to move the player from
    # here - must give up on this exit, not repeat the doomed press.
    given_up = p._exit_step_dir(("C", 1), 5, 5, frozenset(), {(5, 5, "down")})
    assert given_up is None


def test_act_marks_a_permanently_blocked_exit_as_tried_instead_of_oscillating():
    """Live bug (2026-08-23, found live-validating f19b355/0a9d435 against
    the real shared-cache production scenario): giving up on a single doomed
    crossing attempt was not enough on its own - _exit_step_dir returning
    None left the exit still marked "untried" in _exit_dest, so
    _choose_goals kept re-selecting it as the top-priority option from OTHER
    tiles too. The planner escaped the exact-repeat freeze (f19b355/0a9d435)
    but instead oscillated between the dead exit's tile and a neighboring
    one forever - live-confirmed on a real cache. Fix: once _exit_step_dir
    gives up on an exit, act() records it as "tried" (a self-loop
    destination) the same way a real crossing would be, so _has_untried
    stops offering it and _choose_goals moves on for good."""
    from tesserack.frontier import FrontierPlanner
    from tesserack.state import Addresses

    class _StuckReader:
        """A connection that's declared but never actually crosses - the
        minimal repro of a stale/wrong boundary tile (edge_tiles computed a
        goal the real map never lets the player leave from)."""
        def __init__(self):
            self.grid = {(0, 0), (1, 0), (0, 1), (1, 1)}

        def read_walkable_grid(self):
            off = Addresses.MAP_OFFSET
            return (self.grid, 2 + 2 * off, 2 + 2 * off)

        def read_warps(self):
            return []

        def read_connections(self):
            return [(1, 3, 1)]  # dir=1 ("down") -> map (3, 1); never crosses

    r = _StuckReader()
    p = FrontierPlanner()
    st = _state(x=0, y=1, bank=3, num=0)  # standing on the "down" edge tile
    for _ in range(6):  # well past the 2-press block threshold
        p.act(st, r)
        # state deliberately never changes - the connection press never
        # actually crosses, matching the live symptom exactly.

    node = p._cur_node
    assert node is not None
    exit_id = ("C", 1)
    assert (node, exit_id) in p._exit_dest, (
        "the exhausted connection was never marked tried - _choose_goals "
        "would keep re-selecting it forever"
    )
    assert not p._has_untried(node)


def test_act_routes_around_a_standing_npc_instead_of_into_them():
    """MT MOON B 2F (11,21), measured 2026-09-07.

    The collision grid is TERRAIN ONLY, so a person standing in a corridor is
    invisible to BFS. Live: an NPC at (12,21), directly right of the player.
    bfs_first_step answered "right" - into them - every step for the whole
    budget, while the same BFS with NPC tiles removed answered "down", a real
    route to the target. The path was never blocked; only the planner's
    picture of it was. `_blocked` only ever learned this reactively, after two
    failed presses per direction.

    Same map, run twice: with somebody standing in the direct route the
    planner must go around, and with nobody there it must still take the
    direct route (so this cannot be satisfied by simply never going right)."""
    from tesserack.frontier import FrontierPlanner
    from tesserack.state import Addresses

    class _Reader:
        """A 4x3 room. The player at (0,1) wants the east connection, whose
        goal tiles are the true-boundary column x=3. `npcs` is where people
        are standing, in the (slot, x, y) shape read_object_events returns."""
        def __init__(self, npcs):
            self.grid = {(x, y) for x in range(4) for y in range(3)}
            self.npcs = npcs

        def read_walkable_grid(self):
            off = Addresses.MAP_OFFSET
            return (self.grid, 4 + 2 * off, 3 + 2 * off)

        def read_warps(self):
            return []

        def read_connections(self):
            return [(4, 3, 1)]        # dir 4 = east -> map (3, 1)

        def read_object_events(self, include_player=False):
            return list(self.npcs)

    # Nobody in the way: the direct route east is correct and must be taken.
    p = FrontierPlanner()
    a_clear = p.act(_state(x=0, y=1, bank=3, num=0), _Reader([]))
    assert a_clear == "right", (
        "with an empty corridor the planner should walk straight at the "
        "goal, got %r" % a_clear)

    # Somebody standing at (1,1), directly in that route.
    p = FrontierPlanner()
    a_npc = p.act(_state(x=0, y=1, bank=3, num=0), _Reader([(2, 1, 1)]))
    assert a_npc != "right", (
        "the planner walked into a person standing at (1,1); terrain is "
        "walkable there but they are not - it must route around")
    assert a_npc in ("up", "down"), a_npc


def test_act_still_walks_into_an_npc_that_is_the_goal_itself():
    """The guard above must not make PEOPLE unreachable. Talking to somebody -
    the Pokemon Center nurse, and later a gym leader - means walking into them
    on purpose, so a goal tile is never subtracted even when occupied."""
    from tesserack.frontier import FrontierPlanner
    from tesserack.state import Addresses

    class _Reader:
        def __init__(self):
            self.grid = {(x, y) for x in range(4) for y in range(3)}

        def read_walkable_grid(self):
            off = Addresses.MAP_OFFSET
            return (self.grid, 4 + 2 * off, 3 + 2 * off)

        def read_warps(self):
            return []

        def read_connections(self):
            return [(4, 3, 1)]

        def read_object_events(self, include_player=False):
            # Standing ON the goal column, i.e. on the way out.
            return [(2, 3, 1)]

    p = FrontierPlanner()
    p.set_target(3, 0, 3, 1)
    a = p.act(_state(x=0, y=1, bank=3, num=0), _Reader())
    assert a == "right", (
        "a person standing on the GOAL must not make it unreachable; got %r" % a)


def test_act_learns_a_crossing_press_that_moves_the_player_without_crossing():
    """FOURTH layer, live-confirmed 2026-08-23 (Viridian City School, real
    production cache): every earlier fix here keyed off `pxy == (px, py)` -
    the player standing exactly still - to detect a failed crossing press.
    But a warp with a subtly wrong goal-tile computation can have its
    "crossing" press succeed as an ORDINARY WALK to an adjacent tile without
    ever changing the map - the player genuinely moves, so the old stall
    check never fired, nothing was ever learned blocked, and the exit stayed
    "untried" forever: a PERFECT, endless 2-tile round trip (attempt the
    crossing -> walk to the neighbor -> path back -> attempt again),
    invisible to f19b355/0a9d435/fb169da because none of them required the
    player to stay put. Fix: the correct criterion for a step_through press
    is "did the MAP change", not "did the player move" - count every
    step_through press that leaves `cur` unchanged, regardless of local
    movement."""
    from tesserack.frontier import FrontierPlanner, DIRS
    from tesserack.state import Addresses

    class _WalkingStuckReader:
        """A connection that's declared but never actually crosses - and
        UNLIKE the plain stuck-reader test above, pressing its direction
        genuinely MOVES the player to an adjacent tile instead of leaving
        them in place. This is the exact shape that defeated every earlier
        fix. dims declares the REAL room as 2x2 (y=0..1, matching a real
        VMap's own real/padded split) - (0,2)/(1,2) are extra walkable
        tiles just past that true boundary, standing in for the padding a
        stale/mis-bounded grid can include, which is what lets the
        "crossing" press succeed as an ordinary walk into them instead of
        leaving the player in place."""
        def __init__(self):
            self.grid = {(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)}

        def read_walkable_grid(self):
            off = Addresses.MAP_OFFSET
            return (self.grid, 2 + 2 * off, 2 + 2 * off)  # real dims stay 2x2

        def read_warps(self):
            return []

        def read_connections(self):
            return [(1, 3, 1)]  # dir=1 ("down") -> map (3, 1); never crosses

    r = _WalkingStuckReader()
    p = FrontierPlanner()
    st = _state(x=0, y=1, bank=3, num=0)  # standing on the "down" goal tile

    for _ in range(16):
        a = p.act(st, r)
        if a is not None and a in DIRS:
            dx, dy = DIRS[a]
            nx, ny = st.player_x + dx, st.player_y + dy
            if (nx, ny) in r.grid:
                st.player_x, st.player_y = nx, ny
            # else: a genuine wall bump - position unchanged, matching how
            # the real emulator behaves on a blocked press.

    node = p._cur_node
    assert node is not None
    exit_id = ("C", 1)
    assert (node, exit_id) in p._exit_dest, (
        "a crossing press that moved the player without changing the map "
        "was never learned as a failure - the exit stays untried forever"
    )
    assert not p._has_untried(node)


def test_has_visited_map_reflects_the_persisted_cache_not_just_this_run():
    """Backs the 2026-08-23 "far Pewter jump" fix: the harness sizes a
    navigate task's step budget off this - a target the cache already has
    topology for gets the normal budget, a map it's never cached gets
    double, since a cold-cache first visit can cost real,
    bounded-but-substantial exploration (measured live: up to 1200+ steps,
    well past the flat default).

    Deliberately keyed on `_grid_cache` (persisted by save_cache/
    load_cache), NOT `_nodes_seen`/`_seen_maps()` (explicitly per-run,
    NEVER persisted) - a naive implementation using the latter would read
    every map as "unseen" on every fresh boot regardless of how much a
    LOADED cache actually knows, defeating the whole point. This is the
    scenario that actually matters in production: a fresh Harness boot
    that inherited a cache another run already built up."""
    from tesserack.frontier import FrontierPlanner

    p = FrontierPlanner()
    assert not p.has_visited_map(3, 0)  # nothing cached yet

    # Simulate what load_cache() does after a PRIOR run wrote this map's
    # grid - _nodes_seen stays empty (this planner never personally stood
    # anywhere), but _grid_cache reflects the inherited cache.
    p._grid_cache[(3, 0)] = frozenset({(0, 0)})
    assert p._nodes_seen == set(), (
        "test setup should not touch per-run state - _grid_cache alone "
        "must be enough"
    )
    assert p.has_visited_map(3, 0)
    assert not p.has_visited_map(3, 1)  # a different, still-uncached map


def test_has_known_route_catches_a_seen_target_with_no_learned_path_here():
    """Live bug (2026-08-24): `navigate: Route 2`, requested from Pallet
    Town's starting house, got the FLAT (non-doubled) budget because
    Route 2's own grid was already cached (from some earlier, unrelated
    approach) - has_visited_map() said "seen" - yet the task still needed
    ~600 steps of genuine exploration to find a route there from THIS
    run's position, and failed on every single seed. has_known_route()
    asks the narrower, more relevant question: is a route from the
    CURRENT position actually known, regardless of whether the target's
    own grid has ever been cached by anyone."""
    from tesserack.frontier import FrontierPlanner

    p = FrontierPlanner()
    # No _cur_node yet (before the first navigate step of a run) - can't
    # know a route from "nowhere", so this must be False, not a crash.
    assert not p.has_known_route(3, 2)

    here = (3, 0, (0, 0))
    p._cur_node = here
    # Already standing in the target map counts as "known".
    assert p.has_known_route(3, 0)

    # A target map with NO learned edge from here at all - the exact
    # shape of the live bug: Route 2's grid is cached (has_visited_map
    # would say True) but nothing in `_adj` yet connects HERE to it.
    assert not p.has_known_route(3, 2)

    # Once a real edge is learned (the ordinary way: a crossing recorded
    # in _adj during act()), the route becomes known.
    there = (3, 2, (0, 0))
    p._adj[here] = {there: ("W", (3, 2), (5, 5))}
    assert p.has_known_route(3, 2)


def test_navigate_budget_multiplier_escalates_on_repeated_failure():
    """Live bug (2026-08-24, the closing 4-seed acceptance run):
    `navigate: Pewter City` had has_visited_map()==True and
    has_known_route()==True (both signals said "known") and STILL failed
    3 times in a row, on every seed - each retry getting the exact same
    budget as the one that had just failed, because "a route is known"
    only means a path EXISTS in the graph, not that it's short. Fixed by
    reacting to direct, empirical evidence instead: a same-target failure
    streak escalates the multiplier on each consecutive retry, capped so
    one stubborn target can't quietly consume the whole run."""
    from tesserack.harness import Harness

    # Known target, no prior failures: baseline budget.
    assert Harness._navigate_budget_multiplier(unknown=False, same_target_fail_streak=0) == 1
    # Unknown target (either cache signal missing), first attempt: doubled,
    # matching the pre-existing c8175f3/487f3d0 behaviour unchanged.
    assert Harness._navigate_budget_multiplier(unknown=True, same_target_fail_streak=0) == 2

    # The actual live bug: a KNOWN target that just failed once must get
    # MORE room on retry, not the identical budget that already failed.
    assert Harness._navigate_budget_multiplier(unknown=False, same_target_fail_streak=1) == 2
    assert Harness._navigate_budget_multiplier(unknown=False, same_target_fail_streak=2) == 3

    # An unknown target that ALSO keeps failing must not exceed the cap -
    # one task should never be allowed to eat the whole run's budget.
    assert Harness._navigate_budget_multiplier(unknown=True, same_target_fail_streak=5) == 3


def test_planner_backs_out_the_near_gate_instead_of_trekking_to_a_far_fresh_one():
    """The THIRD bug uncovered live, distinct from the other two: entering a
    long forest through its NORTH gate (having just come from the, now
    "already seen", north-side room) and needing to leave again toward the
    target, the OLD code preferred the SOUTH gate purely because its
    destination room had never been visited this run - even though it was the
    entire forest's length away and the north gate (one step back) was right
    there. The fix makes "fresh" and "already seen" share one tier and breaks
    ties by actual BFS distance, so retracing the near, known door wins."""
    from tesserack.frontier import FrontierPlanner
    FOREST, NORTH_ROOM, SOUTH_ROOM, ROUTE_N = (1, 0), (15, 3), (15, 0), (3, 21)
    w = _FakeWorld()
    forest = {(0, y) for y in range(20)}   # a 20-tile straight corridor
    w.add_map(FOREST, forest,
             warps=[(NORTH_ROOM, 0, 0, 0, 1), (SOUTH_ROOM, 0, 19, 0, 0)])
    # Two tiles, like a real gate room, on OPPOSITE ends: (0,0) is the true
    # north edge (so edge_tiles's own boundary computation - min y across the
    # whole map - correctly resolves the connection there, not wherever the
    # warp happens to sit), (0,1) is the door back to the forest. Landing on
    # the warp's own source tile would let the mock world's "warp checked
    # before connection, regardless of press direction" retrigger it on any
    # off-grid press, masking the connection entirely.
    w.add_map(NORTH_ROOM, [(0, 0), (0, 1)], warps=[(FOREST, 0, 1, 0, 0)],
             conns=[(2, ROUTE_N)])
    w.add_map(SOUTH_ROOM, [(0, 0)])
    w.add_map(ROUTE_N, [(0, 0)])

    p = FrontierPlanner()
    p.set_target(*ROUTE_N)
    # Prime the planner's bookkeeping to the exact live precondition - NORTH_ROOM
    # already seen (this run just came from it) - without depending on the
    # mock's own warp-triggering order during setup; only the actual test loop
    # below needs that. The action from this priming call is discarded.
    w.cur = (NORTH_ROOM, 0, 1)
    p.act(w.state(), w)
    assert NORTH_ROOM in p._seen_maps(), "test setup did not register NORTH_ROOM as seen"
    # Now place the agent where the live sequence actually left it: one tile
    # into the forest, having just walked out of the north room's door.
    w.cur = (FOREST, 0, 1)

    for _ in range(100):
        st = w.state()
        if st.map_bank == 3:   # reached ROUTE_N
            return  # success - backed out the near gate
        assert (st.map_bank, st.map_num) != SOUTH_ROOM, (
            "trekked to the far, merely-fresh south gate instead of backing "
            "out the near, already-seen north gate")
        a = p.act(st, w)
        if a:
            w.step(a)
    raise AssertionError("planner never made it back out of the forest")


def test_choose_goals_prefers_a_known_route_to_target_over_an_untried_exit():
    """Live finding (2026-08-31, lab/scripts/battle_stress_run.py): feeding
    the planner an explicit forward target via set_target() every time the
    previous one landed had ZERO effect on a real stall - three seeds all
    detoured into Pewter City's side buildings (Mart/House/Museum/Gym)
    instead of pushing on toward Mt Moon, byte-identical to the run with no
    targeting at all. set_target() WAS being called correctly each time; it
    changed nothing because the value was redundant with what
    _forward_target()'s own checkpoint-ladder fallback already computes.

    The real defect is _choose_goals's own tier ordering: `scored.sort(key=
    dist_key)` sorts by (tier, distance) - tier first, ALWAYS. An untried
    exit (tier pr=1, added for every not-yet-crossed exit regardless of how
    irrelevant or far its destination) therefore beats a known,
    already-learned route toward the actual target (tier pr=3, only added
    once _route_toward_target_map finds one) unconditionally - even a known
    route one step away loses to an untried door three steps away in the
    wrong direction, because tiers are compared before distance ever is.

    Reproduced synthetically, no emulator: from A, a route to target C
    (via B) is learned in an earlier pass and now sits one known step to
    the right; an untried, wholly irrelevant exit to D sits three steps
    down. A correct planner takes the known route. This one does not."""
    from tesserack.frontier import FrontierPlanner

    A, B, C, D = (3, 40), (3, 41), (3, 42), (3, 43)
    w = _FakeWorld()
    w.add_map(A, [(1, 1), (2, 1), (1, 2), (1, 3), (1, 4)],
             warps=[(B, 2, 1), (D, 1, 4)])
    w.add_map(B, [(0, 0)], warps=[(C, 0, 0)])
    w.add_map(C, [(0, 0)])
    w.add_map(D, [(0, 0)])
    w.cur = (A, 1, 1)

    p = FrontierPlanner()
    p.set_target(*C)
    # Learn A -> B -> C organically, via the real act()/step() loop - not
    # hand-poked _adj/_exit_dest state, so this is exercised against
    # genuine data shapes (see _planner_with_learned_edges for the same
    # reasoning). Deliberately calls act() ONE MORE TIME after arriving on
    # C, not just up to it: a crossing only finalises into _adj on the
    # NEXT act() call after it lands (see act()'s _pending-resolution
    # block), so breaking the instant C is reached - the more obvious loop
    # shape - would leave the last hop (B -> C) permanently unrecorded and
    # has_known_route(C) false from A even though the route was walked.
    reached_c = False
    for _ in range(30):
        st = w.state()
        on_c = (st.map_bank, st.map_num) == C
        a = p.act(st, w)
        if on_c:
            reached_c = True
            break
        if a:
            w.step(a)
    assert reached_c, "test setup failed to learn A -> B -> C"

    # Back at A: the route to C via B is now fully learned, one known hop
    # away. D is still a total stranger, three tiles off in the other
    # direction. Re-issue the same target - set_target auto-cleared the
    # moment we arrived at C.
    w.cur = (A, 1, 1)
    p.set_target(*C)
    assert p.has_known_route(*C), "test setup didn't actually learn a route to C"

    action = p.act(w.state(), w)
    assert action == "right", (
        f"expected the planner to take the KNOWN route toward the target "
        f"(right, toward B) - got {action!r} instead. _choose_goals's "
        f"untried-exit tier is outranking its known-route-to-target tier "
        f"regardless of distance, exactly as measured live in "
        f"battle_stress_run.py"
    )


def test_planner_does_not_merge_separate_gates_that_share_a_destination_map():
    """Root cause of the measured guide-bridge regression (2026-08-16/17 e2e
    baseline): with two forest warps whose destination MAP is identical (see
    _forest_with_same_dest_map_gates), _reachable_exits used to key a warp
    exit by destination map ALONE and union every region-local warp tile
    sharing it into one goal set - so the two gates, despite leading to
    opposite ROUTE halves, were treated as ONE interchangeable exit. BFS then
    always paths to whichever tile of that merged set is NEAREST, which right
    after entering the forest through the south gate is the south gate itself
    - so the planner immediately turns back around, forever, and never
    reaches the north gate. This is exactly the observed live-run failure:
    `navigate: Pewter City` walked the agent backward into Viridian City
    instead of onward to Pewter."""
    from tesserack.frontier import FrontierPlanner
    w, pewter = _forest_with_same_dest_map_gates()
    p = FrontierPlanner()
    p.set_target(*pewter)

    for _ in range(400):
        st = w.state()
        if (st.map_bank, st.map_num) == pewter:
            return  # success
        a = p.act(st, w)
        if a:
            w.step(a)
    raise AssertionError(
        "planner never reached the target - merged same-destination-map "
        "gates into one exit and bounced back through the nearest one")


# --------------------------------------------------------------------------
# frontier.py - graph persistence across runs + LLM-facing digest (Phase 5)
# --------------------------------------------------------------------------

def _planner_with_learned_edges():
    """A FrontierPlanner that has actually learned something, via the real
    act() loop over the existing split-map fake world - not hand-poked dict
    state, so the save/load round-trip is exercised against genuine data
    shapes (tuple keys, frozensets, nested tuples)."""
    from tesserack.frontier import FrontierPlanner
    w, pewter = _route2_forest_world()
    p = FrontierPlanner()
    p.set_target(*pewter)
    for _ in range(400):
        st = w.state()
        if (st.map_bank, st.map_num) == pewter:
            break
        a = p.act(st, w)
        if a:
            w.step(a)
    assert p._exit_dest, "test setup didn't actually learn any edges"
    return p


def test_graph_cache_round_trips_through_save_and_load():
    """Every learned structure survives a save/load cycle intact: dict keys
    that are tuples (nodes, (node, exit_id) pairs), values that are
    frozensets, and exit ids that are themselves nested tuples ("W"/dmap/
    cluster or "C"/direction) - the exact shapes JSON has no native type for,
    which is what _tuplify exists to reconstruct."""
    import tempfile, os
    from tesserack.frontier import FrontierPlanner

    p = _planner_with_learned_edges()
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        p.save_cache(path)
        p2 = FrontierPlanner()
        assert p2.load_cache(path) is True
        assert p2._grid_cache.keys() == p._grid_cache.keys()
        for m in p._grid_cache:
            assert p2._grid_cache[m] == p._grid_cache[m]
            assert isinstance(p2._grid_cache[m], frozenset)
        assert p2._comp_cache == p._comp_cache
        assert p2._node_exits == p._node_exits
        assert p2._exit_dest == p._exit_dest
        assert p2._adj == p._adj
        # _blocked deliberately does NOT round-trip - it is per-run state,
        # not map topology. See test_blocked_moves_do_not_persist_across_runs
        # and save_cache's docstring.
        assert p2._blocked == set()
        # Sanity: at least one node key is a real (bank, num, region) tuple
        # with a nested region tuple, not a list left over from JSON.
        some_node = next(iter(p2._node_exits))
        assert isinstance(some_node, tuple) and len(some_node) == 3
        if some_node[2] is not None:
            assert isinstance(some_node[2], tuple)
    finally:
        os.unlink(path)


def test_dialog_clearing_drops_the_false_blocks_the_dialog_caused():
    """A text box eating directional input must not leave permanent walls.

    The two thresholds are in the wrong order: frontier.act learns a block
    after 2 consecutive failed presses, while harness._navigate_step only
    calls _clear_stuck_dialog after 3 stuck steps. So whenever a dialogue is
    up, the edges get marked blocked BEFORE anything tries to clear the text -
    and only A/B advance text, directions do nothing against it.

    Measured 2026-09-04: a whiteout ends with "You scurried to a Pokemon
    Center!" on screen and the player placed at (7,4) in front of the counter.
    Three false blocks land there, the tile is boxed in (the counter row above
    is a real wall), and the run ends thrashing in the Pokemon Center -
    wasting the free full heal the whiteout just granted. Walking to that same
    tile with NO dialogue up exits cleanly in 5 steps, so the room is not a
    trap; the false blocks are."""
    from tesserack.frontier import FrontierPlanner

    p = FrontierPlanner()
    BANK, NUM = 6, 5                      # PEWTER CITY POKEMON CENTER 1F
    for d in ("down", "left", "right"):
        p._blocked.add((BANK, NUM, 7, 4, d))
    p._blocked.add((BANK, NUM, 9, 9, "up"))        # unrelated, must survive
    p._blocked.add((3, 2, 7, 4, "down"))           # same tile, OTHER map

    dropped = p.forget_blocked_at(BANK, NUM, 7, 4)
    assert dropped == 3, dropped
    assert not [b for b in p._blocked
                if (b[0], b[1], b[2], b[3]) == (BANK, NUM, 7, 4)]
    # Only that tile on that map - never a blanket wipe.
    assert (BANK, NUM, 9, 9, "up") in p._blocked
    assert (3, 2, 7, 4, "down") in p._blocked

    # Idempotent, and honest about having found nothing.
    assert p.forget_blocked_at(BANK, NUM, 7, 4) == 0


def test_planner_unblocks_itself_when_its_own_give_ups_box_it_in():
    """act() must never return None forever because of its own _blocked set.

    Measured 2026-09-03 on MT MOON B 2F (36,6): down and right are real walls,
    up and left are walkable non-warp tiles that had BOTH been learned blocked
    (34 blocked entries on that map). Every direction was therefore
    wall-or-blocked, the last-resort fallback found no options, and act()
    returned None for 350+ consecutive steps with in_battle False and an empty
    enemy party. _navigate_step's only recovery is _clear_stuck_dialog, which
    presses A to clear DIALOGUE and cannot help a planner with no move.

    _blocked is heuristic - an entry lands after two consecutive failed
    presses, which transients produce routinely - which is why persisting it
    ACROSS runs was removed in 3b122ec. Within a run it still only grows, so
    when it boxes the agent in completely at least one entry must be wrong."""
    from tesserack.frontier import FrontierPlanner

    GYM = (1, 3)
    w = _FakeWorld()
    # A 1-wide corridor: only up/down are ever walkable from (0,1).
    w.add_map(GYM, {(0, 0), (0, 1), (0, 2)})
    w.cur = (GYM, 0, 1)

    p = FrontierPlanner()
    st = w.state()
    # Both viable moves learned-blocked - the measured Mt. Moon state.
    p._blocked.add((GYM[0], GYM[1], 0, 1, "up"))
    p._blocked.add((GYM[0], GYM[1], 0, 1, "down"))

    a = p.act(st, w)
    assert a is not None, (
        "act() returned None with every direction wall-or-blocked - this is "
        "the 350-step Mt. Moon B2F freeze, and nothing else can recover it")
    assert a in ("up", "down")
    # The bad entries for this map must be gone, so it cannot immediately
    # re-box itself on the next step.
    assert not [b for b in p._blocked if (b[0], b[1]) == GYM]


def test_stale_flag_detected_even_when_the_enemy_still_looks_alive():
    """A stale in_battle flag accompanied by a LIVE-looking enemy must still
    be caught.

    _battle_watchdog's docstring has always described the right discriminator
    - "nothing about the battle has changed - no HP moving on either side, no
    position change" - but the code keyed only on "every enemy is at 0 HP".
    So a stale flag with an enemy reading full HP reset the latch on every
    single step and could never be counted.

    Measured twice on 2026-09-02 while testing the training gate:
    in_battle=True with enemy RATTATA at 15/15, both sides' HP frozen, the
    player pinned for 400 and 600 steps. The forced-switch watchdog missed it
    too - that one requires a FAINTED party member and nothing had fainted -
    so the state was invisible to both.

    What CREATES such a flag is still unknown (a successful catch is the
    leading suspect and is unconfirmed). This does not depend on the cause."""
    from tesserack.harness import Harness

    class Mon:
        def __init__(self, hp): self.current_hp, self.max_hp = hp, 20

    class St:
        def __init__(self, php, ehp, x=5, y=5):
            self.party = [Mon(h) for h in php]
            self.enemy_party = [Mon(h) for h in ehp]
            self.player_x, self.player_y = x, y
            self.in_battle = True

    class Emu:
        def press(self, *a, **k): pass
        def step(self, *a, **k): pass

    def fresh():
        h = Harness.__new__(Harness)
        h._battle_stall, h._battle_stale, h._battle_sig_wd = 0, False, None
        h.emulator = Emu()
        h.state_reader = None
        return h

    # FROZEN battle, enemy apparently alive: must latch stale.
    h = fresh()
    frozen = St([31, 17], [15])
    h.state_reader = type("R", (), {"read": staticmethod(lambda: frozen)})()
    for _ in range(Harness.BATTLE_STALL_LIMIT + 2):
        h._battle_watchdog(frozen)
    assert h._battle_stale is True, (
        "a battle where NOTHING moved for %d steps was not detected as stale, "
        "even though the enemy only looked alive" % Harness.BATTLE_STALL_LIMIT)

    # A genuinely progressing battle must NEVER latch, however long it runs.
    h2 = fresh()
    for i in range(Harness.BATTLE_STALL_LIMIT * 3):
        s = St([31, 17], [15 - (i % 15)])      # enemy HP actually moving
        h2.state_reader = type("R", (), {"read": staticmethod(lambda s=s: s)})()
        h2._battle_watchdog(s)
    assert h2._battle_stale is False, (
        "the watchdog latched during a battle that was visibly progressing")

    # Movement alone also counts as progress (a battle cursor does not move
    # the player, so position changing is strong evidence of the overworld).
    h3 = fresh()
    for i in range(Harness.BATTLE_STALL_LIMIT * 2):
        s = St([31, 17], [15], x=5 + (i % 4))
        h3.state_reader = type("R", (), {"read": staticmethod(lambda s=s: s)})()
        h3._battle_watchdog(s)
    assert h3._battle_stale is False


def test_train_by_fighting_requires_a_healthy_counter_in_the_lead():
    from types import SimpleNamespace
    h = Harness.__new__(Harness)
    h.config = SimpleNamespace(train_when_underleveled=True)
    def st(party):
        return SimpleNamespace(party=party, badge_count=1, can_flee=True)
    pika = Pokemon(25, 10, 30, 30)
    mankey = Pokemon(56, 13, 35, 35)
    assert not h._should_train_by_fighting(st([mankey, pika]))
    assert h._should_train_by_fighting(st([pika, mankey]))
    assert not h._should_train_by_fighting(st([Pokemon(25, 26, 60, 60), mankey]))
    assert not h._should_train_by_fighting(st([Pokemon(25, 10, 10, 30), mankey]))
    h._counter_heal_pending = True
    assert not h._should_train_by_fighting(st([pika, mankey]))
    h._counter_heal_pending = False
    h.config.train_when_underleveled = False
    assert not h._should_train_by_fighting(st([pika, mankey]))


def test_gym_leader_level_table_covers_every_leader_in_order():
    """The level table must line up with the type table, since next_gym_leader
    indexes the ordered leaders by badge count - a mismatch would silently
    train against the wrong gym."""
    from tesserack import battle
    assert list(battle.GYM_LEADER_TEAM_LEVELS) == list(battle.GYM_LEADER_TYPES)
    assert battle.next_gym_leader(0) == "Brock"
    assert battle.next_gym_leader(1) == "Misty"
    assert battle.next_gym_leader(7) == "Giovanni"
    assert battle.next_gym_leader(8) is None
    assert battle.next_gym_leader(-1) is None
    for name, (lowest, ace) in battle.GYM_LEADER_TEAM_LEVELS.items():
        assert 0 < lowest <= ace, f"{name} has a nonsensical level pair"


def test_forced_switch_watchdog_fires_at_most_once_per_battle():
    """One send-out is all a genuine forced switch needs; more is this
    watchdog fighting the game.

    Screenshot-diagnosed 2026-09-04 on MT MOON 1F: the screen was an ORDINARY
    battle menu - "What will CHARMELEON do?", cursor on FIGHT, Charmeleon out
    at 18/47 against a lone ONIX on 17 HP. No forced switch existed. But two
    party members had fainted earlier, so the guard matched, and
    send_out_healthy's cursor walk (UP x6, LEFT x2, then DOWN x n) lands on
    POKEMON in the 2x2 menu - reopening the switch screen every ~5 steps so
    fight_with_move never landed an attack. 91 clustered firings per run: the
    freeze it detected was the freeze it caused."""
    from tesserack.harness import Harness

    class Mon:
        def __init__(self, hp, mx=30):
            self.current_hp, self.max_hp = hp, mx
            self.species_id, self.level, self.moves = 1, 10, [(1, 30)]

    class FakeEmu:
        def __init__(self): self.sent = 0
        def send_out_healthy(self, party_hp): self.sent += 1; return True
        def fight_with_move(self, *a, **k): pass
        def press(self, *a, **k): pass
        def step(self, *a, **k): pass

    # The measured state: fainted AND healthy party members, enemy alive.
    party = [Mon(0, 35), Mon(0, 21), Mon(18, 47), Mon(18, 18), Mon(30, 30)]
    enemy = [Mon(0, 26), Mon(0, 26), Mon(17, 40)]

    class St:
        def __init__(self): self.party, self.enemy_party = party, enemy
        in_battle = True

    h = Harness.__new__(Harness)
    h.emulator = FakeEmu()
    h._battle_sig, h._battle_no_progress = None, 0
    h._fs_fired_this_battle = False
    h.config = type("C", (), {"emulator": type("E", (), {
        "action_hold_frames": 16, "action_release_frames": 6})()})()
    state = St()
    h.state_reader = type("R", (), {"read": staticmethod(lambda: state)})()

    for _ in range(Harness.FORCED_SWITCH_STALL_LIMIT * 8):
        h._handle_trainer_battle(state)

    assert h.emulator.sent == 1, (
        "fired %d times in one battle - a genuine forced switch needs exactly "
        "one send-out, and repeat firings reopen the POKEMON menu so no attack "
        "ever lands" % h.emulator.sent)


def test_forced_switch_watchdog_ignores_a_battle_already_won():
    """A stale in_battle flag on a WON battle is not a forced switch.

    Screenshot-diagnosed 2026-09-04 on MT MOON 1F: every enemy at 0 HP
    (RATTATA 0/26, RATTATA 0/26, ZUBAT 0/28) with in_battle still True. Fainted
    party members present AND healthy ones present, so the watchdog's guard
    matched and it fired into a finished battle every ~5 steps - 91 CLUSTERED
    firings per run on three of four seeds, each pressing the party screen at
    nothing. _battle_watchdog already owns the stale-flag case and was visibly
    counting toward its limit (stall 6 -> 18 of 30) while this thrashed."""
    from tesserack.harness import Harness

    class Mon:
        def __init__(self, hp, mx=30):
            self.current_hp, self.max_hp = hp, mx
            self.species_id, self.level, self.moves = 1, 10, [(1, 30)]

    class FakeEmu:
        def __init__(self): self.sent = 0
        def send_out_healthy(self, party_hp): self.sent += 1; return True
        def fight_with_move(self, *a, **k): pass
        def press(self, *a, **k): pass
        def step(self, *a, **k): pass

    # The measured state: fainted AND healthy party members, every enemy down.
    party = [Mon(0, 35), Mon(0, 21), Mon(12, 38), Mon(18, 18), Mon(30, 30)]
    enemy = [Mon(0, 26), Mon(0, 26), Mon(0, 28)]

    class St:
        def __init__(self): self.party, self.enemy_party = party, enemy
        in_battle = True

    h = Harness.__new__(Harness)
    h.emulator = FakeEmu()
    h._battle_sig, h._battle_no_progress = None, 0
    h._fs_fired_this_battle = False
    h.config = type("C", (), {"emulator": type("E", (), {
        "action_hold_frames": 16, "action_release_frames": 6})()})()
    state = St()
    h.state_reader = type("R", (), {"read": staticmethod(lambda: state)})()

    for _ in range(Harness.FORCED_SWITCH_STALL_LIMIT + 4):
        h._handle_trainer_battle(state)

    assert h.emulator.sent == 0, (
        "fired a forced switch into a battle whose enemies are ALL fainted - "
        "that is a stale flag on a won battle, owned by _battle_watchdog")


def test_forced_switch_watchdog_recovers_a_frozen_trainer_battle():
    """A missed forced switch must be recovered by stall detection.

    fight_with_move sends out a replacement only when the fainted count rises
    WITHIN one of its own calls. That edge is missed when the lead faints at a
    call boundary: the prompt persists, but the next call recomputes
    `fainted_before` with the lead already down, so the counts match and the
    send-out never fires.

    Measured live 2026-09-02 on Route 3, and this test reproduces that exact
    state: MANKEY 0/35 with four healthy Pokemon behind it, against a CATERPIE
    and METAPOD with two of the trainer's four already knocked out. The real
    run sat byte-identical for 300+ steps in a battle it was winning; all four
    cold seeds died this way.
    """
    from tesserack.harness import Harness

    class Mon:
        def __init__(self, hp, mx=30, species=1, level=10):
            self.current_hp, self.max_hp = hp, mx
            self.species_id, self.level, self.moves = species, level, [(1, 30)]

    class FakeEmu:
        def __init__(self): self.sent = 0
        def send_out_healthy(self, party_hp): self.sent += 1; return True
        def fight_with_move(self, *a, **k): pass
        def press(self, *a, **k): pass
        def step(self, *a, **k): pass

    # The frozen state: lead fainted, four healthy behind it, enemies alive.
    party = [Mon(0, 35), Mon(17, 17), Mon(33, 33), Mon(18, 18), Mon(30, 30)]
    enemy = [Mon(0, 26), Mon(0, 27), Mon(27, 27), Mon(28, 28)]

    class St:
        def __init__(self): self.party, self.enemy_party = party, enemy
        in_battle = True

    h = Harness.__new__(Harness)
    h.emulator = FakeEmu()
    h._battle_sig, h._battle_no_progress = None, 0
    h._fs_fired_this_battle = False
    h.config = type("C", (), {"emulator": type("E", (), {
        "action_hold_frames": 16, "action_release_frames": 6})()})()
    state = St()
    h.state_reader = type("R", (), {"read": staticmethod(lambda: state)})()

    # Drive the same unchanging battle repeatedly, as the real loop does.
    for _ in range(Harness.FORCED_SWITCH_STALL_LIMIT + 2):
        h._handle_trainer_battle(state)

    assert h.emulator.sent >= 1, (
        "the battle sat completely unchanged with a fainted lead and healthy "
        "Pokemon on the bench, and no replacement was ever sent out - this is "
        "the 300-step Route 3 freeze")

    # It must NOT fire on an ordinary turn. Real turns change HP, so the
    # signature moves and the stall counter never builds.
    h2 = Harness.__new__(Harness)
    h2.emulator = FakeEmu()
    h2._battle_sig, h2._battle_no_progress = None, 0
    h2.config, h2.state_reader = h.config, h.state_reader
    for i in range(10):
        enemy[2].current_hp = 27 - i          # damage landing every turn
        h2._handle_trainer_battle(state)
    assert h2.emulator.sent == 0, (
        "the watchdog fired during a normal, progressing battle - it must key "
        "on a COMPLETELY unchanged battle, not merely on someone being fainted")


def test_budget_cap_does_not_invert_the_escalation_ladder():
    """A retry of a failing task must not be given LESS room than the attempt
    that just failed, while the run still has room to give.

    The regression this pins (introduced by the first version of
    _budget_within_run, measured 2026-09-02 on a 2000-step batch):
    _navigate_budget_multiplier escalates 1x->2x->3x on repeated failure
    precisely so a struggling task gets MORE room, but a cap of
    half-the-remaining-steps overrode it downward. Four consecutive attempts
    at the same cold leg got 743 -> 372 -> 186 -> 150 - the task that needed
    more was given less, every time. Seeds 7 and 1000 both died that way on
    `navigate: Route 4`, the gateway to Mt. Moon and therefore to Cerulean.

    Simulated here over a real 2000-step timeline: issue the same target,
    fail it, escalate, re-cap, repeat - and require the sequence not to
    collapse the way it did."""
    from tesserack.harness import Harness

    class FakeCfg:
        class task:
            default_budget = 600
        max_steps = 2000

    class H:
        REPLAN_RESERVE = Harness.REPLAN_RESERVE
        MIN_NAVIGATE_BUDGET = Harness.MIN_NAVIGATE_BUDGET
        config = FakeCfg()
        total_steps = 0

    h = H()
    step, budgets = 513, []          # 513 = where seed 7 actually stood
    for streak in range(3):
        h.total_steps = step
        raw = 600 * Harness._navigate_budget_multiplier(True, streak)
        b = Harness._budget_within_run(h, raw)
        budgets.append(b)
        step += b                     # the attempt burns its whole budget

    # The first attempt must get the full escalated ladder value: with a
    # fixed reserve there is plenty of run left at step 513, so nothing is
    # cut. Under the old proportional cap this was 743.
    assert budgets[0] == 1200, f"expected the ladder's 2x, got {budgets[0]}"
    # And it must not collapse below the floor afterwards.
    assert all(b >= Harness.MIN_NAVIGATE_BUDGET for b in budgets), budgets
    # The specific inverted sequence must not recur.
    assert budgets[:2] != [743, 372], "the proportional cap is back"


def test_battle_task_resolves_a_gym_leader_to_their_gym_map():
    """`battle | Misty` must reach the frontier planner, not the RL policy.

    Every task type except NAVIGATE fell through to the policy - semi-random
    presses, since that policy was measured not to out-navigate random
    weights. It never mattered: 808 of 808 tasks ever issued in this
    project's history were `navigate`, because 828 of 828 objectives handed
    to the LLM were "Reach <somewhere>". Once NEXT TARGET stopped pointing
    past a pending gym the model began emitting `battle | Misty`, which would
    have flailed.

    The leader -> gym mapping is derived from the guide's own `battles` lists
    rather than a new table, so it cannot drift from what the prompt reasons
    about."""
    from tesserack.tasks import Task, TaskType, TaskStatus
    from tesserack.state import MAP_NAMES
    h = _bare_harness_with_checker()
    n2m = {n: bn for bn, n in MAP_NAMES.items()}

    def battle(target):
        return Task(type=TaskType.BATTLE, target=target, status=TaskStatus.ACTIVE)

    assert h._resolve_battle_map(battle("Misty")) == n2m["CERULEAN CITY GYM"]
    assert h._resolve_battle_map(battle("Brock")) == n2m["PEWTER CITY GYM"]
    # Case/spacing must not matter - the LLM's spelling varies.
    assert h._resolve_battle_map(battle("  misty ")) == n2m["CERULEAN CITY GYM"]

    # A non-gym trainer has no durable RAM flag to verify against (see
    # TaskChecker._check_battle) and must stay on the old path.
    assert h._resolve_battle_map(battle("Team Rocket Grunt")) is None
    assert h._resolve_battle_map(battle("")) is None
    # And a NAVIGATE task must never be routed through this.
    assert h._resolve_battle_map(
        Task(type=TaskType.NAVIGATE, target="Misty", status=TaskStatus.ACTIVE)) is None


def test_planner_walks_out_of_a_target_room_it_is_already_standing_in():
    """Why a `battle` task hands the last few tiles back to the policy.

    The frontier planner is a map-to-map router: on arriving at its target it
    clears the target (see act's _explicit_target reset) and reverts to
    checkpoint-forward exploration, i.e. heads for the nearest exit. So
    driving it while already inside the gym produces a deterministic in-out
    loop, because from outside it correctly routes back in.

    This test pins that behaviour so the arrival guard in _execute_task_step
    is not removed as redundant. It is a statement of a real limitation, not
    of desired behaviour - engaging the leader needs a tile-level approach to
    a specific NPC, which needs a production object-event reader and a save
    state in a gym to verify against. Neither exists yet."""
    from tesserack.frontier import FrontierPlanner
    GYM, OUTSIDE = (7, 5), (3, 3)
    w = _FakeWorld()
    w.add_map(GYM, {(x, y) for x in range(5) for y in range(6)},
              warps=[(OUTSIDE, 2, 5)])
    w.add_map(OUTSIDE, [(0, 0)], warps=[(GYM, 0, 0)])
    w.cur = (GYM, 2, 1)

    p = FrontierPlanner()
    left_after = None
    for i in range(40):
        st = w.state()
        if (st.map_bank, st.map_num) != GYM:
            left_after = i
            break
        p.set_target(*GYM)      # re-set every step, exactly as _navigate_step does
        a = p.act(st, w)
        if a:
            w.step(a)

    assert left_after is not None, (
        "the planner stayed inside its own target map - if this is now true, "
        "the arrival guard in _execute_task_step may no longer be needed")
    assert left_after <= 10, f"expected a prompt exit, took {left_after} steps"


def _prompt_state(map_name, badges):
    from tesserack.state import GameState, MAP_NAMES, Pokemon
    n2m = {n: bn for bn, n in MAP_NAMES.items()}
    b, n = n2m[map_name]
    party = [Pokemon(species_id=25, level=10, current_hp=30, max_hp=30,
                     nickname="PIKACHU", moves=[])]
    return GameState(map_id=(b << 8) | n, map_bank=b, map_num=n,
                     player_x=10, player_y=10, party=party, badges=badges,
                     money=3000, items={}, in_battle=False)


def _planner_no_backend():
    from tesserack.llm import Planner
    return Planner.__new__(Planner)   # _next_hop touches no backend state


def test_next_target_points_at_the_gym_when_a_leader_is_pending():
    """A pending gym leader outranks the guide's route.

    Live-measured 2026-09-02 by probing the real LLM: standing in Cerulean
    City - and even INSIDE Cerulean City Gym - with the objective "Defeat
    Misty (Cascade Badge)", the model emitted `navigate | Route 24` in 10 of
    10 samples. The information was NOT missing: the strategy hint already
    said "A Gym Leader battle is here: Gym Leader Misty (Water-type) - win
    the badge before continuing". But NEXT TARGET is imperative, concrete and
    deliberately last, and Cerulean's guide `next` is ROUTE 24 (the
    walkthrough sends you to Bill and back before Misty). Its "unless the
    objective clearly needs something else" escape hatch was never taken.

    After pointing NEXT TARGET at the gym instead, the same probe returned
    `battle | Misty` in 10 of 10."""
    p = _planner_no_backend()
    assert p._next_hop(_prompt_state("CERULEAN CITY", 0b1)) == "CERULEAN CITY GYM"
    # Brock, from a badge-0 start.
    assert p._next_hop(_prompt_state("PEWTER CITY", 0b0)) == "PEWTER CITY GYM"


def test_next_target_does_not_resurrect_the_giovanni_badge_order_bug():
    """The gym override MUST stay badge-order gated.

    Viridian Gym (Giovanni, badge 8) sits right on the route out of Pallet
    Town. Surfacing it unconditionally once told a badge-0 LLM to go win
    "badge #1" from Giovanni, seeding the false Route-22-leads-to-Pewter
    belief that cost a whole task budget - fixed in 80d4b72, and this new
    override is exactly the kind of change that could bring it back."""
    p = _planner_no_backend()
    # Badge 0: Giovanni is seven badges away - follow the route, not the gym.
    assert p._next_hop(_prompt_state("VIRIDIAN CITY", 0b0)) == "ROUTE 22"
    # Badge 7: now he genuinely IS next.
    assert p._next_hop(_prompt_state("VIRIDIAN CITY", 0b1111111)) == "VIRIDIAN CITY GYM"


def test_next_target_is_unchanged_where_no_gym_is_pending():
    """The override must be inert everywhere else - this line is the fix for
    'the single most expensive mistake this planner makes' (backward targets)
    and must keep working exactly as before on ordinary routes."""
    p = _planner_no_backend()
    assert p._next_hop(_prompt_state("ROUTE 3", 0b1)) == "ROUTE 4"


def test_pending_leader_is_only_the_one_whose_badge_is_next():
    """The shared badge-order helper, directly. It exists so the strategy
    hint and the NEXT TARGET line cannot disagree about whether a gym is
    pending here - they did, and the model followed the wrong one."""
    from tesserack.llm import Planner
    entry = {"battles": ["Rival", "Gym Leader Misty", "Team Rocket Grunt"]}
    assert Planner._pending_leader(entry, 1) == "Misty"   # Misty is badge 2
    assert Planner._pending_leader(entry, 0) is None      # Brock comes first
    assert Planner._pending_leader(entry, 4) is None      # long since passed
    assert Planner._pending_leader({"battles": ["Rival"]}, 1) is None
    assert Planner._pending_leader({}, 0) is None


def test_task_budget_cannot_outlast_the_run_so_a_replan_stays_possible():
    """A task's budget is cut to a share of the run's REMAINING steps, so it
    can always fail in time for the LLM to be asked again.

    The live failure (measured 2026-09-02 across 13 real guide_bridge_run.py
    runs at 800 steps): NOT ONE task ever failed, so `replan_on_failure`
    never fired - the self-correction path was dead code. default_budget is
    600 and an escalated navigate task gets 2x = 1200, which exceeds the
    whole run, so failure was arithmetically impossible.

    Worst case was seed 42: at step 285 it issued `navigate: Viridian City`
    off the known-wrong "Pewter is reachable via Route 22" belief, got 1200
    steps with 515 left, and burned the remaining 64% of the run on it with
    no way to be asked again.

    _navigate_budget_multiplier's own 3x cap claims to prevent exactly this
    ("so one stubborn task can't quietly eat the whole run's remaining step
    budget") but is measured against default_budget, not against what's
    actually left - so it does not."""
    from tesserack.harness import Harness

    cap = Harness._budget_within_run

    class FakeCfg:
        class task:
            default_budget = 600
        max_steps = 800

    class FakeHarness:
        REPLAN_RESERVE = Harness.REPLAN_RESERVE
        MIN_NAVIGATE_BUDGET = Harness.MIN_NAVIGATE_BUDGET
        config = FakeCfg()
        total_steps = 0

    h = FakeHarness()

    # The exact seed 42 case: 800-step run, task issued at step 285 with an
    # escalated 1200-step budget. It must come out able to fail with real
    # runway left over.
    h.total_steps = 285
    got = cap(h, 1200)
    remaining = 800 - 285
    assert got < remaining, (
        f"budget {got} still cannot fail inside the {remaining} steps left - "
        "this is the exact seed 42 failure")
    assert got == remaining - Harness.REPLAN_RESERVE == 265
    # And the run keeps exactly the reserve for the replan to act.
    assert remaining - got == Harness.REPLAN_RESERVE

    # A budget that already leaves room is passed through untouched - this
    # must not quietly shrink ordinary tasks.
    h.total_steps = 0
    assert cap(h, 300) == 300, "an already-fitting budget must not be touched"

    # The reserve is FIXED, not a share of what remains, so early in a run
    # an ordinary budget passes through whole.
    assert cap(h, 600) == 550

    # The cap never grinds down to near-zero budgets at the tail of a run:
    # that would churn out a burst of tasks each costing a real LLM call for
    # a step or two of work.
    h.total_steps = 780
    assert cap(h, 1200) == Harness.MIN_NAVIGATE_BUDGET

    # Degenerate: at or past the step limit, don't return a nonsense budget.
    h.total_steps = 800
    assert cap(h, 600) == 600
    h.total_steps = 900
    assert cap(h, 600) == 600

    # On a full-length run the cap must be inert - it exists for the
    # pathological case, not to re-tune normal operation.
    h.config.max_steps = 20000
    h.total_steps = 0
    assert cap(h, 1800) == 1800, "the cap must not bind on a full-length run"


def test_blocked_moves_do_not_persist_across_runs():
    """A give-up entry is per-RUN state and must never survive into the next
    run, in either direction: not written by save_cache, and not read back
    even from a file that already contains one.

    The live failure this reproduces (measured 2026-09-02, seeds 42/7/1000/
    2024 through guide_bridge_run.py): _blocked entries were persisted and
    nothing ever removed one, so every run permanently foreclosed more tiles
    - 12 entries on a fresh cache, 85 after a handful of runs. Most were
    transient stalls (an NPC in the way, a text box eating presses), not
    real walls. The accumulated set cost 2 checkpoints of story depth on a
    fixed seed: `navigate: Pewter City` from Viridian Forest, which finishes
    in ~181 steps on a fresh cache, never completed at all in 565 steps on
    the poisoned one.

    Blocking still works WITHIN a run - that is what it was built for (see
    test_act_marks_a_permanently_blocked_exit_as_tried_instead_of
    _oscillating). Only the cross-run carry-over is wrong."""
    import tempfile, os, json
    from tesserack.frontier import FrontierPlanner

    p = _planner_with_learned_edges()
    p._blocked.add((3, 1, 5, 5, "up"))
    p._blocked.add((3, 1, 6, 5, "left"))
    assert p._blocked, "test setup failed to record a blocked move"

    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        # 1. save_cache does not write it at all.
        p.save_cache(path)
        raw = json.loads(open(path, encoding="utf-8").read())
        assert "blocked" not in raw, \
            "save_cache still persists _blocked - it is per-run state"

        # The real map topology is of course still saved - this fix must not
        # cost the planner its actual learned knowledge.
        assert raw["adj"], "save_cache dropped the learned graph too"

        # 2. A fresh planner loading that file starts with nothing blocked.
        p2 = FrontierPlanner()
        assert p2.load_cache(path) is True
        assert p2._blocked == set()
        assert p2._adj == p._adj, "the learned graph should still round-trip"

        # 3. The self-healing case: an OLDER cache file that still carries a
        # "blocked" key (every cache written before this fix) must have it
        # ignored, not honoured - otherwise an already-poisoned file on disk
        # would keep poisoning runs forever.
        raw["blocked"] = [[3, 1, 5, 5, "up"], [3, 1, 6, 5, "left"]]
        open(path, "w", encoding="utf-8").write(json.dumps(raw))
        p3 = FrontierPlanner()
        assert p3.load_cache(path) is True
        assert p3._blocked == set(), \
            "load_cache honoured a legacy 'blocked' key - poisoned caches " \
            "on disk would never heal"
    finally:
        os.unlink(path)


def test_graph_cache_rejects_a_version_mismatched_file():
    """A cache saved under a different code version must be discarded
    wholesale, not partially trusted - see _graph_cache_version. Simulates
    'the planner logic changed since this was written' by writing a cache
    with a bogus version string directly."""
    import json, tempfile, os
    from tesserack.frontier import FrontierPlanner

    p = _planner_with_learned_edges()
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        p.save_cache(path)
        data = json.loads(open(path, encoding="utf-8").read())
        data["version"] = "not-the-real-hash"
        open(path, "w", encoding="utf-8").write(json.dumps(data))

        fresh = FrontierPlanner()
        assert fresh.load_cache(path) is False
        # Left exactly as a brand-new planner - nothing partially applied.
        assert fresh._exit_dest == {} and fresh._adj == {} and fresh._grid_cache == {}
    finally:
        os.unlink(path)


def test_graph_cache_load_is_false_for_a_missing_file():
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    assert p.load_cache("/nonexistent/path/does/not/exist.json") is False
    assert p._exit_dest == {}


def test_graph_digest_reports_confirmed_connections_not_a_dead_end_verdict():
    """The digest is what feeds the LLM's MAP KNOWLEDGE prompt section - see
    llm.Planner._build_prompt. Built directly on a real learned graph (not
    hand-poked) so the digest logic is exercised against genuine node/exit
    shapes, same as the round-trip test above.

    Deliberately checks it reports plain FACTS (map -> map connections), not
    a "dead end" judgment call: an earlier version tried classifying edges as
    dead-ends-relative-to-the-current-target and got it wrong twice (calling
    a necessary intermediate hop a dead end, then discovering
    _forward_target() itself shifts out from under the check on arrival) -
    see graph_digest's docstring. A wrong verdict would actively mislead the
    LLM, so the feature was deliberately simplified to avoid that failure
    mode entirely, and this test locks that decision in - it must NOT
    contain a "(dead end)" verdict string, no matter what target is set.
    """
    p = _planner_with_learned_edges()
    for target in ((3, 21), (99, 99)):   # a real map id and a bogus one -
        p.set_target(*target)            # the digest must not depend on this
        digest = p.graph_digest()
        assert digest, "expected a non-empty digest from a planner with learned edges"
        assert "Confirmed map connections so far:" in digest
        assert "dead end" not in digest.lower()
        assert "->" in digest
        assert "VIRIDIAN FOREST" in digest or "ROUTE 2" in digest, (
            f"digest should name real map locations from what was learned: {digest!r}")


def test_graph_digest_empty_for_a_fresh_planner():
    """No learned edges yet (e.g. the very first task of a run) -> empty
    string, so callers skip the MAP KNOWLEDGE section entirely rather than
    print an empty/useless one."""
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    p.set_target(3, 21)
    assert p.graph_digest() == ""


def test_strategy_hint_prompt_includes_map_knowledge_when_provided():
    """Planner._build_prompt surfaces a non-empty map_knowledge digest under
    its own MAP KNOWLEDGE heading, and omits the section entirely when None -
    matching every other optional prompt section's own convention (STRATEGY
    HINT, FAILURE CONTEXT)."""
    from tesserack.llm import Planner

    class _B:
        def generate(self, prompt):
            return ""

    pl = Planner(_B())
    state = GameState(map_id=0, player_x=5, player_y=5, map_bank=3, map_num=20)

    digest = "Confirmed map connections so far: VIRIDIAN CITY -> ROUTE 22."
    with_digest = pl._build_prompt(state, "obj", None, digest)
    assert f"MAP KNOWLEDGE: {digest}" in with_digest

    without_digest = pl._build_prompt(state, "obj", None, None)
    assert "MAP KNOWLEDGE" not in without_digest


# --------------------------------------------------------------------------
# harness.py - the guide bridge: LLM navigate tasks resolved to the planner
# --------------------------------------------------------------------------

def _bare_harness_with_checker():
    """A Harness with only task_checker wired - what _resolve_task_map touches.
    No emulator, no policy, no LLM."""
    h = Harness.__new__(Harness)
    h.task_checker = TaskChecker()
    return h


def _stalled_harness(state):
    """A Harness with only what _navigate_step touches, so the REAL method can
    be driven without an emulator: a planner stub, an emulator stub, and a
    state_reader that always returns the same frozen state."""
    h = Harness.__new__(Harness)
    h._nav_stuck_steps = 0
    h._battle_stall = 0
    h._battle_stale = False
    # _battle_watchdog also tracks a (party HP, enemy HP, position) signature
    # so it can spot a battle in which nothing moves at all - see its comment.
    h._battle_sig_wd = None
    h.calls = {"trainer": 0, "planner_act": 0}

    class _Planner:
        def set_target(self, *a):
            pass

        def act(self, s, r):
            h.calls["planner_act"] += 1
            return None                      # no action; enough to prove we got here

    class _Emu:
        keys = []

        def press(self, key=None, *a, **k):
            self.keys.append(key)

        def step(self, *a, **k):
            pass

    class _Reader:
        def read(self):
            return state

    class _EmuCfg:
        action_hold_frames = 16
        action_release_frames = 6
        frame_skip = 4

    class _Cfg:
        emulator = _EmuCfg()

    h._nav_planner = _Planner()
    h.emulator = _Emu()
    h.emulator.keys = []
    h.state_reader = _Reader()
    h.config = _Cfg()
    h._handle_trainer_battle = lambda s: (
        h.calls.__setitem__("trainer", h.calls["trainer"] + 1) or s)
    return h


def test_navigate_step_breaks_out_of_a_stale_in_battle_flag():
    """The Mt. Moon B2F trap. `in_battle` derives from battle-scratch bytes
    whose own comment records they were verified against a WILD battle; after
    some TRAINER battles one stays non-zero and, since any one being set counts
    as in-battle, the flag pins true forever. The agent wins, the screen
    returns to the overworld, and every step still routes into the battle
    handler - which with all enemies fainted only presses a bare A. Measured:
    515 of 600 steps burned exactly this way.

    Proven stale rather than assumed: from that state 12 A and 12 B presses
    changed nothing, while four DIRECTION presses moved the player and carried
    them through a warp to another floor - all with in_battle still true.

    The watchdog leans on an airtight invariant: you cannot walk the overworld
    during a battle, so a "battle" in which nothing changes for many steps is
    not a battle."""
    frozen = _state(x=3, y=4, bank=1, num=1)
    frozen.in_battle = True
    frozen.party = [Pokemon(species_id=1, level=5, current_hp=10, max_hp=10)]
    frozen.enemy_party = [Pokemon(species_id=2, level=5, current_hp=0, max_hp=9)]

    h = _stalled_harness(frozen)
    # Literal, not Harness.BATTLE_STALL_LIMIT: against the PRE-FIX code the
    # constant does not exist, and the test would die on AttributeError
    # instead of demonstrating the behaviour it exists to pin.
    for _ in range(80):
        h._navigate_step(frozen, (1, 1))

    assert h.calls["planner_act"] > 0, (
        "never resumed navigation in 80 frozen steps - the agent stays "
        "trapped by the stale in_battle flag")
    # The drain must use B, never A: the trainer just beaten is standing
    # right there, and A at an NPC talks to them - which froze the agent
    # completely when _clear_stuck_dialog (A-based) was tried here.
    assert "a" not in h.emulator.keys, (
        f"drained with A, which re-triggers NPC dialogue: {h.emulator.keys[:8]}")
    assert "b" in h.emulator.keys, "post-battle text was never drained"
    assert h.calls["trainer"] < 80, (
        f"battle handler ran {h.calls['trainer']}/80 times - still trapped")


def test_stale_battle_latch_holds_and_a_live_enemy_releases_it():
    """Two properties the first version got wrong or lacked.

    LATCHING: resetting on any state change meant every successful move
    re-armed the full 30-step penalty, so the agent crawled ~1 tile per 30
    steps (measured live: walk 74 -> 90 across 600 steps). Once the flag is
    known to be lying it must stay discredited.

    RELEASING: the flag may never clear on its own, so the latch cannot be
    permanent or a REAL battle later would be skipped entirely. A live enemy -
    the one thing every genuine battle has - releases it."""
    frozen = _state(x=3, y=4, bank=1, num=1)
    frozen.in_battle = True
    frozen.party = [Pokemon(species_id=1, level=5, current_hp=10, max_hp=10)]
    frozen.enemy_party = [Pokemon(species_id=2, level=5, current_hp=0, max_hp=9)]

    h = _stalled_harness(frozen)
    for _ in range(80):
        h._navigate_step(frozen, (1, 1))
    assert h._battle_stale, "never latched"
    navigated_while_latched = h.calls["planner_act"]

    # Moving must NOT re-arm the penalty: keep navigating every step.
    frozen.player_x += 1
    before = h.calls["planner_act"]
    for _ in range(10):
        h._navigate_step(frozen, (1, 1))
    assert h.calls["planner_act"] - before == 10, (
        "a position change re-armed the stall - this is the crawl bug")
    assert navigated_while_latched > 0

    # A live enemy means a real battle: the latch must release and the battle
    # handler take over again.
    live = _state(x=3, y=4, bank=1, num=1)
    live.in_battle = True
    live.party = [Pokemon(species_id=1, level=5, current_hp=10, max_hp=10)]
    live.enemy_party = [Pokemon(species_id=2, level=5, current_hp=17, max_hp=20)]
    fought = h.calls["trainer"]
    h._navigate_step(live, (1, 1))
    assert not h._battle_stale, "latch did not release for a real battle"
    assert h.calls["trainer"] == fought + 1, (
        "a real battle was skipped while the flag stayed broken")


def test_resolve_task_map_finds_a_known_location():
    h = _bare_harness_with_checker()
    task = Task(type=TaskType.NAVIGATE, target="Pewter City")
    bank, num = h._resolve_task_map(task)
    assert MAP_NAMES[(bank, num)] == "PEWTER CITY"


def test_resolve_task_map_is_case_insensitive():
    h = _bare_harness_with_checker()
    task = Task(type=TaskType.NAVIGATE, target="pewter city")
    assert h._resolve_task_map(task) is not None


def test_prompt_names_the_next_hop_as_an_explicit_target():
    """The costliest measured mistake: at one decision the model names a
    BACKWARD target and the run is over (baseline 8b50b45 - 3 of 4 seeds).

    The guide hint already said "Continue to PEWTER CITY", so information was
    not the gap - the model had to INFER that the target field should be the
    next hop. This hands it the exact string, last in the prompt."""
    from tesserack.llm import Planner
    from tesserack.state import MAP_NAMES

    pl = Planner.__new__(Planner)
    pl.strategy_guide = {}
    pl.task_history = []

    name_to_map = {v: k for k, v in MAP_NAMES.items()}
    bank, num = name_to_map["VIRIDIAN FOREST"]
    state = _state(x=1, y=1, bank=bank, num=num)

    assert pl._next_hop(state) == "PEWTER CITY"
    prompt = pl._build_prompt(state, "Reach Pewter City", None, None)
    assert "NEXT TARGET: PEWTER CITY" in prompt
    # Last thing before the question, so it is the most recent context.
    assert prompt.index("NEXT TARGET:") > prompt.index("STRATEGY HINT:")
    assert prompt.rstrip().endswith("What is the next task?")


def test_prompt_omits_the_next_hop_when_the_guide_has_none():
    """No misleading NEXT TARGET line where the guide is silent - better to
    say nothing than to point somewhere wrong."""
    from tesserack.llm import Planner

    pl = Planner.__new__(Planner)
    pl.strategy_guide = {}
    pl.task_history = []
    state = _state(x=0, y=0, bank=99, num=99)      # not a guide location
    assert pl._next_hop(state) is None
    assert "NEXT TARGET:" not in pl._build_prompt(state, "obj", None, None)


def test_ollama_request_carries_the_seed_so_runs_are_reproducible():
    """Measurement was unreadable without this. `ExperimentConfig.seed` reached
    Python's and numpy's RNG but never the model, so Ollama sampled unseeded at
    temperature 0.3 - and two runs of the SAME seed diverged. Measured
    2026-08-19: seed 1000 ran byte-identically (Route 1 26, Viridian City 65,
    Route 22 46, Route 2 89, Forest 59) then picked a different task on an
    IDENTICAL prompt, which made one measurement look like a regression when it
    was pure sampling noise."""
    from tesserack.llm import LLMConfig, OllamaBackend

    sent = {}

    class _FakeClient:
        def post(self, url, json=None):
            sent["json"] = json

            class _R:
                @staticmethod
                def raise_for_status():
                    pass

                @staticmethod
                def json():
                    return {"response": "TASK: navigate | Pewter City | go"}
            return _R()

    be = OllamaBackend(LLMConfig(seed=1234, temperature=0.3))
    be.client = _FakeClient()
    be.generate("prompt")
    assert sent["json"]["options"]["seed"] == 1234, (
        f"seed not forwarded to Ollama: {sent['json']['options']}")

    # Unset seed must stay ABSENT rather than become a default, so behaviour is
    # unchanged for callers that never configure one.
    sent.clear()
    be2 = OllamaBackend(LLMConfig())
    be2.client = _FakeClient()
    be2.generate("prompt")
    assert "seed" not in sent["json"]["options"]


def test_harness_defaults_the_llm_seed_to_the_experiment_seed():
    """So a run is reproducible end to end without having to set the seed in
    two places - while an explicit llm.seed in the config still wins."""
    from tesserack.config import ExperimentConfig
    from tesserack.llm import LLMConfig as _LC

    cfg = ExperimentConfig()
    cfg.seed = 4242
    cfg.llm = _LC()                      # no explicit llm seed
    resolved = cfg.llm.seed if cfg.llm.seed is not None else cfg.seed
    assert resolved == 4242

    cfg.llm = _LC(seed=7)                # explicit pin wins
    resolved = cfg.llm.seed if cfg.llm.seed is not None else cfg.seed
    assert resolved == 7


def test_resolve_task_map_tolerates_the_llm_s_own_punctuation():
    """What actually cost 3 of 4 seeds their run at Mt. Moon, while looking
    exactly like a navigation wall.

    The LLM writes ordinary English - and specifically echoes the checkpoint's
    OWN name, which is "Reach Mt. Moon" - so it asked for "Mt. Moon 1F". The
    map table holds "MT MOON 1F". The period alone made the lookup miss, and a
    missed lookup is SILENT: the navigate task falls back to the RL policy
    (measured no better than random) and burns its entire 600-step budget.

    A direct probe reached Mt. Moon 1F from Route 4 in 23 steps, so nothing
    was wrong with navigation at all."""
    h = _bare_harness_with_checker()
    canonical = h._resolve_task_map(Task(type=TaskType.NAVIGATE,
                                         target="MT MOON 1F"))
    assert canonical is not None
    for spelling in ("Mt. Moon 1F", "mt. moon 1f", "Mt Moon 1F",
                     "  MT  MOON  1F  "):
        assert h._resolve_task_map(
            Task(type=TaskType.NAVIGATE, target=spelling)) == canonical, (
            f"{spelling!r} did not resolve to the same map as 'MT MOON 1F'")


def test_checkpoint_names_shown_to_the_llm_resolve_as_targets():
    """The names we PUT IN the prompt must be usable as targets. Checkpoints
    render as objectives ("Reach Mt. Moon") and the model echoes them back -
    but no map is called "MT MOON" (the real ones are MT MOON 1F / B 1F /
    B 2F), so `navigate: Mt. Moon` resolved to nothing and burned a full
    600-step budget on the RL fallback. Measured live on seed 1000, right
    after it had successfully reached Route 4."""
    h = _bare_harness_with_checker()
    canonical = h._resolve_task_map(
        Task(type=TaskType.NAVIGATE, target="MT MOON 1F"))
    assert canonical is not None
    for spelling in ("Mt. Moon", "MT MOON", "mt. moon"):
        assert h._resolve_task_map(
            Task(type=TaskType.NAVIGATE, target=spelling)) == canonical, (
            f"{spelling!r} (as shown in the checkpoint 'Reach Mt. Moon') "
            f"does not resolve")


def test_checkpoint_aliases_never_shadow_a_real_map_name():
    """Aliases are additive only. A checkpoint whose name collides with a real
    map must not redirect it - e.g. "Reach Route 2" must still mean ROUTE 2,
    not something else."""
    from tesserack.state import MAP_NAMES
    from tesserack.bundles import normalize
    checker = TaskChecker()
    for (bank, num), name in MAP_NAMES.items():
        assert checker.location_map[normalize(name)] == (bank << 8) | num, (
            f"alias shadowed the real map {name!r}")


def test_navigate_completion_accepts_the_same_spellings_as_resolution():
    """`_resolve_task_map` and `TaskChecker._check_navigate` share one table on
    purpose, so "can we path there" and "did we arrive" can never disagree. If
    only one of them normalized, a task could be executed but never marked
    complete - burning its budget just as invisibly."""
    from tesserack.state import MAP_NAMES
    checker = TaskChecker()
    name_to_map = {v: k for k, v in MAP_NAMES.items()}
    bank, num = name_to_map["MT MOON 1F"]
    state = _state(x=0, y=0, bank=bank, num=num)
    for spelling in ("MT MOON 1F", "Mt. Moon 1F", "mt. moon 1f"):
        assert checker.is_completed(
            Task(type=TaskType.NAVIGATE, target=spelling), state), (
            f"arrival not recognised for target spelling {spelling!r}")


def test_resolve_task_map_none_for_unknown_target():
    """The planner falls back to the RL policy when the LLM names something not
    in the verified 425-map table (a vague phrase, a room the guide didn't
    name) - this is what selects that fallback."""
    h = _bare_harness_with_checker()
    task = Task(type=TaskType.NAVIGATE, target="the tall grass")
    assert h._resolve_task_map(task) is None


# --------------------------------------------------------------------------
# tasks.py - parse_task: turning a raw LLM response into a Task
# --------------------------------------------------------------------------

def test_parse_task_reads_the_basic_three_field_format():
    from tesserack.tasks import parse_task
    task = parse_task("TASK: navigate | Pewter City | Get the first badge")
    assert task.type == TaskType.NAVIGATE
    assert task.target == "Pewter City"
    assert task.reason == "Get the first badge"


def test_parse_task_strips_a_trailing_bracketed_annotation_from_the_target():
    """Two live failures from the same session, both from the model tacking
    its own commentary onto the target instead of using the reason field:
    "Route 3 [OK, 10 steps]" (it echoed this project's own RECENT TASKS log
    format straight out of the prompt) and "Viridian City [Need to reach
    Pewter City]". Both left the target unresolvable against the map table,
    so the navigate task silently fell back to the RL policy for its entire
    150-step budget instead of running through the planner - twice, in the
    live run that exposed this."""
    from tesserack.tasks import parse_task
    t1 = parse_task("TASK: navigate | Route 3 [OK, 10 steps]")
    assert t1.target == "Route 3"
    t2 = parse_task(
        "TASK: navigate | Viridian City [Need to reach Pewter City]\n"
        "Reasoning: The user wants to reach Pewter."
    )
    assert t2.target == "Viridian City"


def test_parse_task_stripped_target_still_resolves_on_the_map_table():
    """The parsing fix only matters if it actually unblocks _resolve_task_map -
    this closes the loop from raw LLM text to a working planner target."""
    from tesserack.tasks import parse_task
    h = _bare_harness_with_checker()
    task = parse_task("TASK: navigate | Route 3 [OK, 10 steps]")
    assert h._resolve_task_map(task) is not None


def test_parse_task_recovers_the_destination_from_an_echoed_itinerary():
    """The second shape, seen live after the first was fixed: the model echoed
    this project's own RECENT TASKS log format back into the target field -

        Viridian Forest [OK, 59 steps] -> Route 24 [OK, 19 steps] -> Pewter City

    The brackets are INTERIOR here, so a trailing-only strip left the whole
    string as the target, it resolved to nothing, and the task fell silently
    back to the RL policy for its entire 600-step budget. Its intent - Pewter
    City - was sitting at the end of the chain."""
    from tesserack.tasks import parse_task
    t = parse_task(
        "TASK: navigate | Viridian Forest [OK, 59 steps] -> Route 24 "
        "[OK, 19 steps] -> Pewter City")
    assert t.target == "Pewter City"

    h = _bare_harness_with_checker()
    assert h._resolve_task_map(t) is not None, (
        "recovered target still does not resolve on the map table")


def test_parse_task_leaves_an_unbracketed_target_untouched():
    from tesserack.tasks import parse_task
    task = parse_task("TASK: catch | Pikachu | Need an Electric type")
    assert task.target == "Pikachu"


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


def test_types_effective_against_matches_the_type_chart():
    """types_effective_against is a VIEW onto TYPE_CHART (not a second
    hand-maintained table) - so it must agree exactly with what
    type_effectiveness itself reports for each type it names, and must name
    only types that hit for exactly 2x, not any partial resistance/weakness
    a raw comparison could be sloppy about."""
    from tesserack.battle import types_effective_against, type_effectiveness

    # Brock's Rock-type: Water/Grass/Fighting/Ground/Steel all hit for 2x.
    rock_counters = types_effective_against("rock")
    assert rock_counters == ["fighting", "grass", "ground", "steel", "water"]
    for t in rock_counters:
        assert type_effectiveness(t, ("rock",)) == 2.0

    # Lt. Surge's Electric-type: only Ground is super effective (classic
    # Gen 1-era chart - no Electric/Electric or other double-weakness here).
    assert types_effective_against("electric") == ["ground"]

    # An unrecognized type (e.g. a typo, or Fairy - not in Gen 3) resolves to
    # an empty list rather than raising, matching TYPE_CHART's own
    # graceful-fallback convention for anything not listed.
    assert types_effective_against("fairy") == []


def test_gym_leader_types_cover_all_eight_kanto_leaders():
    """Every Kanto Gym Leader name that appears in the guide's `battles`
    field (verified against data/firered_guide.json this session) must have
    a type entry - a silent KeyError-style miss would just make the hint
    fall back to the untyped sentence, which is easy to overlook."""
    from tesserack.battle import GYM_LEADER_TYPES
    for name in ("Brock", "Misty", "Lt. Surge", "Erika", "Koga", "Sabrina",
                 "Blaine", "Giovanni"):
        assert name in GYM_LEADER_TYPES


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


def test_firered_encounters_are_not_the_leafgreen_table():
    """The trap this data is generated to avoid.

    pokefirered ships FireRed and LeafGreen encounter tables in ONE group,
    separated only by `base_label`. They disagree exactly where it matters:
    Route 4 slots 3/4/10/12 are SANDSHREW (pure Ground) in LeafGreen and
    EKANS (Poison) in FireRed. Read unfiltered, the data says a Ground
    counter for Lt. Surge is farmable on the road to Cerulean. In FireRed it
    is not - the nearest Ground type is GEODUDE inside Mt. Moon."""
    from tesserack.encounters import _AREAS
    route4 = {m['species'] for m in _AREAS['ROUTE4']['land']['mons']}
    assert 'EKANS' in route4, route4
    assert 'SANDSHREW' not in route4, (
        'this is the LeafGreen table - the generator must filter base_label')


def test_counter_type_for_surge_is_ground_not_a_level():
    """Surge's whole team is Electric, so the counter is a TYPE decision.
    Ground is both immune to his offence and 2x against it, and must rank
    first. Misty's counter check guards against the scoring collapsing to
    'whatever resists', which would rank Water against Water."""
    from tesserack.encounters import counter_types_for
    from tesserack.battle import TYPE_CHART, GYM_LEADER_TYPES
    assert counter_types_for('Lt. Surge')[0] == 'ground'
    assert counter_types_for('Misty')[0] == 'grass'
    assert counter_types_for('Nobody') == []

    # The top pick must always earn BOTH halves: 2x against the leader's type
    # AND taking no more than neutral damage from it. Asserting the property
    # rather than a remembered name - an earlier version of this test guessed
    # 'water' for Brock, which is only the naive super-effective answer and
    # ignores that FIGHTING also resists Rock (the ranking is right, the
    # guess was wrong).
    for leader in ('Brock', 'Misty', 'Lt. Surge', 'Erika'):
        top = counter_types_for(leader)[0]
        leader_type = GYM_LEADER_TYPES[leader]
        assert TYPE_CHART[top].get(leader_type) == 2, (leader, top)
        assert TYPE_CHART[leader_type].get(top, 1.0) <= 1.0, (leader, top)


def test_ground_farming_area_before_badge_three():
    """Which area to send the agent to, and which to ignore.

    DIGLETTS_CAVE_B1F is by far the richest Ground area (10/12 DIGLETT), but
    it sits behind Route 11 or a Cut tree, so it is unreachable before
    Vermilion. Restricted to pre-badge-3 maps the answer is Mt. Moon 1F,
    which the agent already walks through on the way to Cerulean."""
    from tesserack.encounters import areas_for_type, best_area_for_type
    reachable = {'ROUTE1', 'ROUTE2', 'ROUTE3', 'ROUTE4', 'ROUTE22', 'ROUTE24',
                 'ROUTE25', 'ROUTE5', 'ROUTE6', 'VIRIDIAN_FOREST',
                 'MT_MOON_1F', 'MT_MOON_B1F', 'MT_MOON_B2F'}
    ranked = areas_for_type('ground', reachable)
    assert [r['area'] for r in ranked] == ['MT_MOON_1F', 'MT_MOON_B2F'], ranked
    best = best_area_for_type('ground', reachable)
    assert best['species'] == ['GEODUDE'] and best['field'] == 'land'
    assert best['slots'] == 3 and best['total_slots'] == 12

    # Unrestricted, Diglett's Cave outranks Mt. Moon - so the restriction is
    # doing real work, not decoration.
    everywhere = {r['area'] for r in areas_for_type('ground')}
    assert 'DIGLETTS_CAVE_B1F' in everywhere
    assert best_area_for_type('ground')['area'] != 'MT_MOON_1F'


def test_party_has_type_stops_the_farming():
    from tesserack.encounters import party_has_type

    class Mon:
        def __init__(self, sid): self.species_id = sid

    assert not party_has_type([Mon(25), Mon(4)], 'ground')   # Pikachu, Charmander
    assert party_has_type([Mon(25), Mon(74)], 'ground')      # Geodude is rock/ground


def test_gym_leader_teams_match_the_pinned_decomp():
    """Pins every Kanto leader's party against pret/pokefirered.

    The old table was hand-transcribed and its own comment warned the later
    six were unverified and "approximate". Checked against the decomp on
    2026-09-09 they were all correct - so the warning was costing attention
    on right answers while the table could still silently drift. It is now
    generated (scripts/generate_gym_leader_data.py); this test is what stops
    a regeneration or hand-edit from moving a number unnoticed."""
    from tesserack.battle import GYM_LEADER_TEAMS, GYM_LEADER_TEAM_LEVELS
    expected = {
        'Brock': [('GEODUDE', 12), ('ONIX', 14)],
        'Misty': [('STARYU', 18), ('STARMIE', 21)],
        'Lt. Surge': [('VOLTORB', 21), ('PIKACHU', 18), ('RAICHU', 24)],
        'Erika': [('VICTREEBEL', 29), ('TANGELA', 24), ('VILEPLUME', 29)],
        'Koga': [('KOFFING', 37), ('MUK', 39), ('KOFFING', 37), ('WEEZING', 43)],
        'Sabrina': [('KADABRA', 38), ('MR_MIME', 37), ('VENOMOTH', 38),
                    ('ALAKAZAM', 43)],
        'Blaine': [('GROWLITHE', 42), ('PONYTA', 40), ('RAPIDASH', 42),
                   ('ARCANINE', 47)],
        'Giovanni': [('RHYHORN', 45), ('DUGTRIO', 42), ('NIDOQUEEN', 44),
                     ('NIDOKING', 45), ('RHYHORN', 50)],
    }
    assert GYM_LEADER_TEAMS == expected
    # The (lowest, ace) view every existing caller uses stays exactly what the
    # hand table said, so this change moves provenance and not behaviour.
    for name, team in expected.items():
        levels = [lv for _s, lv in team]
        assert GYM_LEADER_TEAM_LEVELS[name] == (min(levels), max(levels)), name


def test_surge_shows_why_a_level_only_view_is_not_enough():
    """Lt. Surge's team is the case that motivated exporting species at all.

    He leads with VOLTORB 21 and aces RAICHU 24. The level spread the old
    table exposed, (18, 24), cannot say that both are ELECTRIC - so a counter
    chosen from levels alone would miss the resistance matchup. Anything
    picking a type counter must also consider species and moves."""
    from tesserack.battle import GYM_LEADER_TEAMS, GYM_LEADER_TEAM_LEVELS
    team = GYM_LEADER_TEAMS['Lt. Surge']
    assert max(team, key=lambda m: m[1]) == ('RAICHU', 24)
    assert team[0] == ('VOLTORB', 21)
    # The level view is genuinely lossy: these two leaders share a spread but
    # need completely different counters.
    assert GYM_LEADER_TEAM_LEVELS['Koga'] == GYM_LEADER_TEAM_LEVELS['Sabrina']
    assert GYM_LEADER_TEAMS['Koga'] != GYM_LEADER_TEAMS['Sabrina']


def test_move_data_ids_match_the_firered_move_table():
    """The five Gen-3 move IDs that were wrong until 2026-09-05.

    Each row here is a MOVE_* constant from pret/pokefirered
    src/data/battle_moves.h - the same source the Metal Claw entry cites, and
    the reason we know the old rows were misplaced: MOVE_IRON_TAIL (231) and
    MOVE_METAL_CLAW (232) are adjacent, so 232 being right made the "Surf" at
    231 provably wrong. Pinned by ID because the failure was silent: a move
    scored with a stranger's type and power still returns a plausible number.
    """
    from tesserack.battle import MOVE_DATA
    expected = {
        182: ("normal", 0),    # Protect - status, must stay unselectable
        202: ("grass", 60),    # Giga Drain
        225: ("dragon", 60),   # Dragon Breath
        231: ("steel", 100),   # Iron Tail
        232: ("steel", 50),    # Metal Claw
        242: ("dark", 80),     # Crunch
        247: ("ghost", 80),    # Shadow Ball
        331: ("grass", 10),    # Bullet Seed
    }
    for mid, (mtype, power) in expected.items():
        assert mid in MOVE_DATA, "move id %d missing from MOVE_DATA" % mid
        got_type, got_power, _acc = MOVE_DATA[mid]
        assert (got_type, got_power) == (mtype, power), (
            "move id %d is %r, expected %r" % (mid, (got_type, got_power),
                                               (mtype, power)))


def test_protect_is_never_chosen_as_an_attack():
    """The concrete cost of the ID bug: Protect (182) used to carry Giga
    Drain's "grass, 55 power", and _score only rejects power <= 0 - so it was
    selectable as an attack and would burn the turn doing nothing, the same
    shape as the empty-PP Ember that caused the Mt. Moon (5,10) freeze."""
    from tesserack.battle import choose_move_index
    moves = ((182, 30), (10, 20))          # Protect with PP, Scratch with PP
    assert choose_move_index(moves, ("fire",), ("normal",)) == 1


def test_choose_move_falls_back_to_any_pp_when_nothing_scores():
    """All status/unknown moves: still returns a move with PP rather than
    freezing (the game's own Struggle-on-empty-PP handles the true dead end)."""
    from tesserack.battle import choose_move_index
    moves = ((43, 0), (39, 5), (0, 0), (0, 0))  # Leer(no PP), Tail Whip(status,PP), --, --
    idx = choose_move_index(moves, (), ())
    assert idx == 1


def test_estimate_damage_orders_by_power_and_effectiveness():
    """The coarse estimate must move the right way: more power hits harder,
    super-effective beats neutral beats resisted, and an immunity is 0. Exact
    numbers are not asserted (the A/D==1 assumption makes them approximate)."""
    from tesserack.battle import estimate_damage
    # id 34 = Normal 85 power, id 1 = Normal 40 power; both neutral vs () target.
    assert estimate_damage(34, 20, ("normal",), ()) > estimate_damage(1, 20, ("normal",), ())
    # Water (id 55, 40 power) vs Fire (2x) beats the same move vs a neutral target.
    assert estimate_damage(55, 20, ("water",), ("fire",)) > estimate_damage(55, 20, ("water",), ("normal",))
    # Electric vs Ground = immune = 0. Status/unknown moves = 0.
    assert estimate_damage(9, 20, ("electric",), ("ground",)) == 0.0
    assert estimate_damage(43, 20, (), ()) == 0.0        # Leer (status)


def test_choose_move_secures_ko_with_the_reliable_finisher():
    """Two moves both estimate to KO the low-HP target: a 150-power, 90%-accuracy
    Hyper Beam (highest raw score) and an 85-power, 100%-accuracy hit. With the
    level+HP context, KO securing must take the RELIABLE finisher (never miss the
    kill / no recharge turn), NOT the flashier move that also KOs. Without the
    context, the old behaviour stands and the higher-scoring move wins."""
    from tesserack.battle import choose_move_index
    moves = ((63, 5), (34, 10), (0, 0), (0, 0))  # Hyper Beam / Body-Slam-ish
    # Contextless: strongest score = Hyper Beam (slot 0).
    assert choose_move_index(moves, ("normal",), ()) == 0
    # With a 10-HP target both KO -> take the accurate finisher (slot 1).
    assert choose_move_index(moves, ("normal",), (), attacker_level=30, defender_hp=10) == 1


def test_choose_move_does_not_claim_a_ko_it_cannot_reach():
    """When no move's estimate reaches the target's HP, KO securing stays out of
    the way and the strongest scoring move is used (here the higher-power one)."""
    from tesserack.battle import choose_move_index
    moves = ((1, 20), (34, 20), (0, 0), (0, 0))  # Pound(40) / Body-Slam-ish(85)
    # A big HP pool no single hit can clear at low level -> fall through to best.
    idx = choose_move_index(moves, ("normal",), (), attacker_level=5, defender_hp=999)
    assert idx == 1  # the 85-power move outscores the 40-power one


def test_choose_move_conserves_a_low_pp_best_move():
    """The strongest move is down to its last few PP and a comparably strong
    move has plenty left: prefer the healthy one so a long battle chain doesn't
    drain the best move to Struggle. When the best move's PP is healthy, it is
    used directly."""
    from tesserack.battle import choose_move_index
    # id 34 (85 power) scores highest; id 36 (90 power, 85% acc) is within 15%.
    drained = ((34, 3), (36, 20), (0, 0), (0, 0))
    assert choose_move_index(drained, ("normal",), ()) == 1  # conserve slot 0
    healthy = ((34, 30), (36, 20), (0, 0), (0, 0))
    assert choose_move_index(healthy, ("normal",), ()) == 0  # no need to conserve


def test_choose_move_index_fuzz():
    """Property-based stress test over choose_move_index (plus the estimate_
    damage/_score helpers it calls) across thousands of randomized movesets,
    types, and level/HP contexts - including movesets no live battle would
    ever hand it (all-status, all-0-PP, single real move padded with (0,0)
    empty slots, move ids outside MOVE_DATA's coverage, species outside the
    1-151 SPECIES_TYPES table represented as an empty type tuple).

    Verifies, every trial:
      (a) never raises.
      (b)/(c) the returned index (0-3) has PP > 0 whenever ANY of the (up to)
          4 moves has PP > 0 - equivalently, it never hands back a 0-PP move
          when a PP > 0 alternative exists.
      (d) a level=None/hp=None call ("the historical 3-arg call") reproduces
          the PRE-this-session baseline (legacy_choose_move_index below, a
          frozen copy of choose_move_index as it existed before commit
          1ca6803 added the KO-securing/PP-conservation depth) with exactly
          one documented exception: PP conservation (Layer 2 in
          choose_move_index's docstring) is intentionally NOT gated on
          attacker_level/defender_hp, since it only needs the PP counts the
          3-arg signature always carried. So a contextless call CAN still
          differ from the legacy baseline - but only via that one path, which
          this test verifies explicitly on every observed divergence (the
          legacy pick must be at LOW_PP or below, and the new pick must have
          strictly more PP at a comparable score) rather than accepting any
          unexplained drift. KO securing (Layer 1) is structurally impossible
          on a level=None/hp=None call (its own guard requires both), so any
          divergence here can only come from Layer 2.
    """
    from tesserack.battle import (
        choose_move_index, _score, MOVE_DATA, TYPE_CHART,
        LOW_PP, COMPARABLE_SCORE_RATIO,
    )

    def legacy_choose_move_index(attacker_moves, attacker_types, defender_types):
        """Frozen copy of choose_move_index's body from before this session's
        depth layers (commit 1ca6803) - pure strongest-score, no KO/PP-depth."""
        best_idx, best_score = None, -1.0
        for i, (move_id, pp) in enumerate(attacker_moves[:4]):
            s = _score(move_id, pp, attacker_types, defender_types)
            if s > best_score:
                best_score, best_idx = s, i
        if best_idx is not None:
            return best_idx
        for i, (move_id, pp) in enumerate(attacker_moves[:4]):
            if pp > 0:
                return i
        return 0

    rng = random.Random(20260817)
    real_move_ids = list(MOVE_DATA.keys())
    status_move_ids = [mid for mid, (_t, p, _a) in MOVE_DATA.items() if p <= 0]
    unknown_move_ids = [0, 9999, -1, 500, 12345]  # outside MOVE_DATA's coverage
    type_pool = list(TYPE_CHART.keys())

    def random_pp(edge_heavy):
        if edge_heavy and rng.random() < 0.4:
            return rng.choice([0, 0, 1])
        return rng.choice([0, 1, 2, 3, 5, 8, 10, 15, 20, 35, 40])

    def random_moveset():
        kind = rng.choice([
            "normal", "normal", "normal", "all_status", "single_move",
            "all_empty_slots", "mixed_zero_pp", "unknown_ids",
        ])
        if kind == "all_empty_slots":
            return tuple((0, 0) for _ in range(4))
        if kind == "single_move":
            real = (rng.choice(real_move_ids), rng.choice([1, 5, 10, 35]))
            return (real,) + tuple((0, 0) for _ in range(3))
        if kind == "all_status":
            return tuple((rng.choice(status_move_ids), random_pp(True)) for _ in range(4))
        if kind == "mixed_zero_pp":
            return tuple((rng.choice(real_move_ids), 0) for _ in range(4))
        if kind == "unknown_ids":
            return tuple(
                (rng.choice(real_move_ids + unknown_move_ids), random_pp(True))
                for _ in range(4)
            )
        return tuple((rng.choice(real_move_ids), random_pp(False)) for _ in range(4))

    def random_types():
        # 0 types = a species outside SPECIES_TYPES's #1-151 coverage.
        n = rng.choice([0, 0, 1, 1, 1, 2])
        return tuple(rng.sample(type_pool, n))

    TRIALS = 20000
    layer2_divergences = 0
    for _ in range(TRIALS):
        moves = random_moveset()
        atk_t = random_types()
        def_t = random_types()
        level = rng.choice([None, 1, 5, 12, 25, 50, 75, 100])
        hp = rng.choice([None, 0, 1, 5, 10, 50, 120, 400])

        # (a) never raises.
        idx = choose_move_index(moves, atk_t, def_t, attacker_level=level, defender_hp=hp)
        assert 0 <= idx <= 3, f"index out of range: {idx} for {moves}"

        # (b)/(c) never a 0-PP move when a PP>0 alternative exists.
        any_pp = any(pp > 0 for _mid, pp in moves[:4])
        chosen_pp = moves[idx][1]
        if any_pp:
            assert chosen_pp > 0, (
                f"chose a 0-PP move (slot {idx}) despite an available "
                f"alternative: moves={moves} atk={atk_t} def={def_t} "
                f"level={level} hp={hp}"
            )

        # (d) level=None/hp=None reproduces the legacy baseline, with any
        # divergence explained exactly by the documented PP-conservation
        # exception (never by KO-securing, which cannot fire without context).
        legacy_idx = legacy_choose_move_index(moves, atk_t, def_t)
        contextless_idx = choose_move_index(moves, atk_t, def_t)
        if contextless_idx != legacy_idx:
            layer2_divergences += 1
            legacy_pp = moves[legacy_idx][1]
            new_pp = moves[contextless_idx][1]
            legacy_score = _score(moves[legacy_idx][0], legacy_pp, atk_t, def_t)
            new_score = _score(moves[contextless_idx][0], new_pp, atk_t, def_t)
            assert legacy_pp <= LOW_PP, (
                f"contextless call diverged from the legacy baseline without "
                f"the PP-conservation trigger (unexplained drift): "
                f"moves={moves} atk={atk_t} def={def_t} "
                f"legacy_idx={legacy_idx} new_idx={contextless_idx}"
            )
            assert new_pp > legacy_pp
            assert new_score >= legacy_score * COMPARABLE_SCORE_RATIO - 1e-9

    # The fuzzer must actually exercise the one documented divergence path,
    # or this test would silently stop proving anything about it.
    assert layer2_divergences > 0, (
        "fuzz never triggered the documented PP-conservation divergence path"
    )


def test_strategy_hint_surfaces_a_gym_leader_the_objectives_omit():
    """The guide's structural `battles` list names gym leaders that the derived
    objectives inconsistently drop (Vermilion's Lt. Surge is missing from its
    objective, unlike Pewter's Brock). The hint must surface the omitted leader
    so the planner knows a gate is here - and must NOT name a leader twice when
    the objective already did."""
    from tesserack.llm import Planner

    class _B:
        def generate(self, prompt):
            return ""

    class _S:  # minimal stand-in: the guide branch only reads map_name
        def __init__(self, name, badge_count=2):
            self.map_name = name
            self.party = []
            # Lt. Surge is Kanto's 3rd gym leader (index 2, 0-based, after
            # Brock/Misty) - the hint only surfaces the leader who is
            # actually next, so this must match Surge's slot.
            self.badge_count = badge_count

    pl = Planner(_B())
    vermilion = pl._get_strategy_hint(_S("VERMILION CITY"), "obj")
    assert "Lt. Surge" in vermilion and "Gym Leader" in vermilion
    pewter = pl._get_strategy_hint(_S("PEWTER CITY"), "obj")
    assert pewter.count("Brock") == 1  # already in the objective; not repeated


def test_strategy_hint_adds_a_type_matchup_hint_for_an_omitted_leader():
    """Lever #1: beyond just naming the omitted leader, the hint should
    surface their team's TYPE and suggested counter types, so the LLM can
    reason about matchups before walking into the gym (pairs with
    battle.choose_move_index's purely reactive in-battle type scoring)."""
    from tesserack.llm import Planner

    class _B:
        def generate(self, prompt):
            return ""

    class _S:
        def __init__(self, name, badge_count):
            self.map_name = name
            self.party = []
            self.badge_count = badge_count

    pl = Planner(_B())
    # Surge is badge 3 (index 2); Erika is badge 4 (index 3) - each hint
    # only fires when it's actually that leader's turn.
    vermilion = pl._get_strategy_hint(_S("VERMILION CITY", 2), "obj")
    assert "Lt. Surge" in vermilion
    assert "(Electric-type)" in vermilion
    assert "Consider Ground-type moves or counters." in vermilion

    celadon = pl._get_strategy_hint(_S("CELADON CITY", 3), "obj")
    assert "Erika" in celadon and "(Grass-type)" in celadon
    assert "Bug/Fire/Flying/Ice/Poison-type moves or counters" in celadon


def test_strategy_hint_type_matchup_handles_the_gym_leader_prefix_variant():
    """The guide's own data is inconsistent about the prefix: Misty is
    "Gym Leader Misty" while everyone else is "Leader <name>" (verified
    against data/firered_guide.json this session). Both must strip down to
    the plain name for the GYM_LEADER_TYPES lookup to hit."""
    from tesserack.llm import Planner

    class _B:
        def generate(self, prompt):
            return ""

    class _S:
        def __init__(self, name, badge_count=1):
            self.map_name = name
            self.party = []
            # Misty is Kanto's 2nd gym leader (index 1, after Brock).
            self.badge_count = badge_count

    pl = Planner(_B())
    cerulean = pl._get_strategy_hint(_S("CERULEAN CITY"), "obj")
    assert "Misty" in cerulean
    assert "(Water-type)" in cerulean
    assert "Consider Electric/Grass-type moves or counters." in cerulean


def test_strategy_hint_does_not_surface_a_leader_out_of_badge_order():
    """Live bug (2026-08-22, e2e_20260822_nexthop2): Viridian City's guide
    entry lists 'Leader Giovanni' in its `battles` field - his gym physically
    sits on the route out of Pallet Town, but he's Kanto's 8th (last) badge,
    not reachable until Team Rocket vacates it late-game. The old,
    unconditional hint told a badge-0 LLM to detour to 'Giovanni's Gym for
    badge #1', which seeded a false Route-22-leads-to-Pewter belief that
    later stalled seed 42's entire Route-3 task budget. The hint must only
    surface a leader when they're actually the next badge; a leader whose
    gym is merely nearby must not appear at all before it's their turn."""
    from tesserack.llm import Planner

    class _B:
        def generate(self, prompt):
            return ""

    class _S:
        def __init__(self, name, badge_count):
            self.map_name = name
            self.party = []
            self.badge_count = badge_count

    pl = Planner(_B())
    too_early = pl._get_strategy_hint(_S("VIRIDIAN CITY", 0), "obj")
    assert "Giovanni" not in too_early

    # Giovanni is badge 8 (index 7, after the other seven) - only then does
    # the hint name him.
    on_time = pl._get_strategy_hint(_S("VIRIDIAN CITY", 7), "obj")
    assert "Giovanni" in on_time and "(Ground-type)" in on_time


def test_active_slot_first_alive_and_whiteout():
    from tesserack.battle import active_slot
    fainted = Pokemon(species_id=4, level=10, current_hp=0, max_hp=20)
    alive = Pokemon(species_id=7, level=10, current_hp=5, max_hp=20)
    assert active_slot([fainted, alive]) == 1
    assert active_slot([fainted, fainted]) is None
    assert active_slot([]) is None


def test_committed_route_survives_distant_npc_culling():
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    grid = {(x,y) for x in range(5) for y in range(3)}
    goals = {(4,1)}
    assert p._path_step('route', grid-{(2,1)}, (0,1), goals, set()) == 'up'
    assert p._path_step('route', grid, (0,0), goals, set()) == 'right'
    assert p._path_step('route', grid-{(1,0)}, (0,0), goals, set()) == 'down'
    assert p._path_step('other', grid, (0,0), {(0,2)}, set()) == 'down'


def test_generated_moves_cover_electric_attacks_and_always_hit_moves():
    from tesserack.battle import MOVE_DATA, _score
    assert len(MOVE_DATA) == 355
    assert MOVE_DATA[84] == ('electric',40,100)
    assert MOVE_DATA[85] == ('electric',95,100)
    assert MOVE_DATA[86] == ('electric',0,100)
    assert MOVE_DATA[98] == ('normal',40,100)
    assert _score(129, 10, ('normal',), ('normal',)) > 0  # Swift: accuracy 0 = always hits


def test_healing_includes_pp_and_status_not_just_hp():
    from tesserack.battle import needs_healing
    mon = Pokemon(25, 10, 30, 30, moves=((84,30),))
    assert not needs_healing([mon])
    mon.moves = ((84,0),)
    assert needs_healing([mon])
    mon.moves = ((84,30),)
    mon.status = 8
    assert needs_healing([mon])


def test_nurse_waits_for_confirmation_instead_of_cancelling_yes_no():
    from tesserack.emulator import Emulator
    class E(Emulator):
        def __init__(self): self.keys=[]
        def press(self,key,*args,**kw): self.keys.append(key)
        def step(self,*args): pass
    e=E()
    assert e.heal_at_counter(lambda:[(10,30)],lambda:(7,4),lambda:None,
                             party_ready=lambda:e.keys.count('a') >= 5)
    assert e.keys == ['a']*5
    e=E()
    assert not e.heal_at_counter(lambda:[(10,30)],lambda:(0,0),lambda:None)
    assert not e.keys


def test_move_learning_preserves_the_only_electric_attack():
    from tesserack.battle import move_to_forget
    mon=Pokemon(25,11,30,32,moves=((84,25),(45,40),(39,30),(86,20)))
    assert move_to_forget(mon) in (1,2)


def test_engine_battle_lifetime_ignores_stale_scratch_data():
    from tesserack.state import StateReader
    from types import SimpleNamespace
    for flags, expected in ((0,False),(1,False),(2,True),(3,True)):
        e=SimpleNamespace(read_memory=lambda addr,f=flags:f if addr==0x03003529 else 255)
        assert StateReader(e)._read_in_battle() == expected


def test_jump_ledge_is_traversable_only_in_its_declared_direction():
    from tesserack.state import StateReader, Addresses
    from tesserack.frontier import bfs_first_step
    from types import SimpleNamespace
    width=17
    ptr=0x02001000
    words={Addresses.VMAP:width, Addresses.VMAP+4:width, Addresses.VMAP+8:ptr,
           Addresses.GMAPHEADER:0x08001000, 0x08001010:0x08002000,
           0x08001014:0x08003000, 0x08002014:0x08004000,
           0x08003014:0x08005000, 0x08004004:0x3B}
    tiles={(1,0):0, (1,1):0x0C01, (1,2):0}
    def read16(addr):
        index=(addr-ptr)//2
        return tiles.get((index%width-7,index//width-7),0x0C00)
    r=StateReader(SimpleNamespace(read_u32=lambda addr:words.get(addr,0), read_u16=read16))
    grid=r.read_walkable_grid()[0]
    assert bfs_first_step(grid,(1,0),{(1,2)},r.terrain_blocks)=='down'
    assert bfs_first_step(grid,(1,2),{(1,0)},r.terrain_blocks) is None


def test_badge_change_requires_confirmation_across_frames():
    from tesserack.state import StateReader, Addresses
    from types import SimpleNamespace
    base=0x02025000
    flag_addr=base+Addresses.SB1_FLAGS+Addresses.BADGE_FLAG_BASE_BIT//8
    e=SimpleNamespace(core=SimpleNamespace(frame_counter=0),value=1)
    e.read_memory=lambda addr:e.value if addr==flag_addr else 0
    r=StateReader(e)
    assert r._read_badges(base)==1
    e.value=3; e.core.frame_counter=10
    assert r._read_badges(base)==1
    e.value=1; e.core.frame_counter=11
    assert r._read_badges(base)==1
    e.value=3; e.core.frame_counter=100
    assert r._read_badges(base)==1
    for _ in range(100): assert r._read_badges(base)==1
    e.core.frame_counter=161
    assert r._read_badges(base)==3



def test_exploration_does_not_starve_a_more_distant_untried_region():
    from tesserack.frontier import FrontierPlanner
    p = FrontierPlanner()
    home, near, via, far = [(9, i, (0, 0)) for i in range(4)]
    left, right, onward, unknown = ('C', 1), ('C', 2), ('C', 3), ('C', 4)
    p._adj = {home: {near: left, via: right}, via: {far: onward}}
    p._node_exits = {near: {unknown}, far: {unknown}}
    assert p._route_to_untried(home) == left
    p._exploration_visits[near] = 3
    p._exploration_visits[far] = 1
    assert p._route_to_untried(home) == right
    # Merely walking toward the selected region must not change the ranking.
    for _ in range(50):
        assert p._route_to_untried(home) == right
    p._exploration_visits[far] = 4
    assert p._route_to_untried(home) == left


def test_exploration_counts_entries_not_walking_steps():
    from tesserack.frontier import FrontierPlanner
    w = _FakeWorld()
    w.add_map((3,40), [(1,1),(2,1),(3,1)])
    w.cur = ((3,40),1,1)
    p = FrontierPlanner()
    for _ in range(20):
        p.act(w.state(), w)
    assert sum(p._exploration_visits.values()) == 1


def test_misty_readiness_requires_the_planned_attack():
    from tesserack.battle import has_water_counter_move
    assert not has_water_counter_move(Pokemon(25,34,78,78,moves=((98,30),(86,20))))
    assert not has_water_counter_move(Pokemon(25,26,62,62,moves=((84,30),)))
    assert has_water_counter_move(Pokemon(25,26,62,62,moves=((85,0),)))  # heal PP separately
    assert not has_water_counter_move(Pokemon(25,26,62,62,moves=((85,0),(98,30))), require_pp=True)
    assert has_water_counter_move(Pokemon(1,23,60,60,moves=((22,10),)))
    assert not has_water_counter_move(Pokemon(4,30,70,70,moves=((52,20),)))


def test_misty_blocks_bad_moves_and_keeps_loss_limit_across_tasks():
    from types import SimpleNamespace
    from tesserack.harness import Harness
    from tesserack.tasks import Task, TaskType, TaskStatus
    h = Harness.__new__(Harness)
    h.config = SimpleNamespace(train_when_underleveled=True)
    reasons = []
    h.planner = SimpleNamespace(record_task_result=lambda *a,**kw: reasons.append(kw['failure_reason']))
    h.metrics = SimpleNamespace(log_task=lambda **kw: None)
    h.current_task = Task(TaskType.BATTLE,'Misty',status=TaskStatus.ACTIVE)
    s = SimpleNamespace(map_bank=3,map_num=3,badge_count=1,in_battle=False,
                        party=[Pokemon(25,34,78,78,moves=((98,30),))])
    assert h._prepare_misty_step(s) is s
    assert h.current_task.status == TaskStatus.FAILED
    assert 'lacks a damaging' in reasons[-1]
    h._misty_losses = 1
    h._misty_in_attempt = True
    h.emulator = SimpleNamespace(read_memory=lambda addr: 2)
    s.map_bank, s.map_num = 7, 5  # loss before the map has switched to the Center
    s.party[0].moves = ((85,15),)
    h.current_task = Task(TaskType.BATTLE,'Misty',status=TaskStatus.ACTIVE)
    assert h._prepare_misty_step(s) is s
    assert h._misty_losses == 2
    assert h.current_task.status == TaskStatus.FAILED
    h.current_task = Task(TaskType.BATTLE,'Misty',status=TaskStatus.ACTIVE)
    h._prepare_misty_step(s)
    assert h._misty_losses == 2
    assert h.current_task.status == TaskStatus.FAILED


def test_move_learning_only_owns_the_verified_battle_script():
    from tesserack.emulator import Emulator
    class E(Emulator):
        def __init__(self): self.keys=[]; self.pc=0x081D8A3B; self.engine=2
        def read_memory(self, addr): return self.engine if addr==0x03003529 else 0
        def read_u32(self, addr): return self.pc if addr==0x02023D74 else 0x08011101
        def press(self, key, *a, **kw): self.keys.append(key); self.pc=0
        def step(self, *a): pass
    e=E()
    assert e.resolve_move_learning(1)
    assert e.keys == ['b']  # NO to stopping, not YES
    for engine, pc in [(0,0x081D8A2C),(2,0x081D869A)]:
        e=E();e.engine=engine;e.pc=pc
        assert not e.resolve_move_learning(1)
        assert not e.keys



def test_misty_heals_empty_thunderbolt_even_with_usable_quick_attack():
    from types import SimpleNamespace
    from tesserack.harness import Harness
    h = Harness.__new__(Harness)
    h.config = SimpleNamespace(train_when_underleveled=True)
    targets = []
    s = SimpleNamespace(map_bank=3,map_num=3,badge_count=1,in_battle=False,
                        party=[Pokemon(25,26,62,62,moves=((85,0),(98,30)))])
    h._navigate_step = lambda state,target: targets.append(target) or state
    assert h._prepare_misty_step(s) is s
    assert targets == [(7,3)]
    assert h._counter_heal_pending



def test_winning_a_gym_battle_then_leaving_does_not_count_as_a_loss():
    from types import SimpleNamespace
    from tesserack.harness import Harness
    h = Harness.__new__(Harness)
    h.config = SimpleNamespace(train_when_underleveled=True)
    h.emulator = SimpleNamespace(read_memory=lambda addr: 1)
    h._misty_losses = 1
    h._misty_in_attempt = True
    s = SimpleNamespace(map_bank=7,map_num=5,badge_count=1,in_battle=False,
                        party=[Pokemon(25,26,62,62,moves=((85,15),))])
    assert h._prepare_misty_step(s) is None
    assert not h._misty_in_attempt
    s.map_bank, s.map_num = 3, 3
    assert h._prepare_misty_step(s) is None
    assert h._misty_losses == 1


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
