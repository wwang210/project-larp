"""Progress must distinguish returns, unknown regions and actual preparation."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.progress import ProgressTracker, misty_readiness
from tesserack.state import GameState, Pokemon


def state(bank=3, num=22, x=1, badges=1, level=26, moves=None):
    return GameState(map_id=bank * 256 + num, map_bank=bank, map_num=num,
                     player_x=x, player_y=1, badges=badges,
                     party=[Pokemon(25, level, 62, 62,
                                    moves=moves if moves is not None else [(85, 15)])])


class ProgressTests(unittest.TestCase):
    def test_round_trip_and_final_action_are_counted(self):
        events = []
        tracker = ProgressTracker(lambda name, row: events.append((name, row)))
        tracker.observe(0, state(), (1, 1))
        tracker.observe(2, state(bank=7, num=3), (4, 4), activity='healing_trip')
        tracker.observe(5, state(), (1, 1))
        tracker.observe(6, state(badges=3), (1, 1))
        result = tracker.summary()
        self.assertEqual(result['observed_steps'], 6)
        self.assertEqual(sum(x['steps'] for x in result['steps_by_location']), 6)
        self.assertEqual(result['steps_by_activity'], {'navigation': 3, 'healing_trip': 3})
        self.assertEqual(result['region_transitions'], 2)
        self.assertEqual(result['current']['location']['number'], 22)
        self.assertEqual(result['badges_gained'], 2)
        self.assertEqual(result['initial_badges'], 1)

    def test_region_discovery_is_not_movement_but_east_and_west_differ(self):
        tracker = ProgressTracker(lambda *_: None)
        tracker.observe(0, state())
        tracker.observe(1, state(), (1, 1))
        tracker.observe(2, state(x=75), (75, 1))
        tracker.observe(3, state(), (1, 1))
        self.assertEqual(tracker.summary()['region_transitions'], 2)
        self.assertEqual(tracker.summary()['unchanged_position_steps'], 1)

    def test_misty_requires_level_move_pp_and_health(self):
        ready = misty_readiness(state(), True)
        self.assertTrue(ready['ready'])
        self.assertIn('underleveled', misty_readiness(state(level=25), True)['blockers'])
        self.assertIn('training_disabled', misty_readiness(state(level=25), False)['blockers'])
        self.assertIn('missing_counter_move', misty_readiness(state(moves=[(98, 30)]), True)['blockers'])
        self.assertIn('healing_needed', misty_readiness(state(moves=[(85, 0), (98, 30)]), True)['blockers'])
        injured = state()
        injured.party[0].current_hp = 10
        self.assertFalse(misty_readiness(injured, True)['ready'])
        self.assertFalse(misty_readiness(state(), True, losses=2)['ready'])
        self.assertFalse(misty_readiness(state(), True, heal_pending=True)['ready'])

    def test_fallback_party_and_empty_party(self):
        s = state()
        s.party = []
        self.assertEqual(misty_readiness(s, True)['blockers'], ['no_party'])
        s.party = [Pokemon(4, 30, 70, 70, moves=[(52, 25)])]
        self.assertIn('missing_counter_move', misty_readiness(s, True)['blockers'])


if __name__ == '__main__':
    unittest.main()
