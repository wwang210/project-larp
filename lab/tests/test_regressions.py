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

from tesserack.config import UnitTestRewardsConfig
from tesserack.policy import Experience, PolicyNetwork
from tesserack.state import GameState, Pokemon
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
