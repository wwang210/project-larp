import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.story import (help_bill_step, rocket_step, needs_fossil_interaction,
                            surge_counter, vermilion_gym_step, surge_switch_step)
from tesserack.state import GameState, Pokemon
from tesserack.tasks import Task, TaskType, TaskChecker
from tesserack.progress import next_gym_readiness


class StoryTests(unittest.TestCase):
    def test_approach_tree_before_trusting_camera_culled_objects(self):
        h = SimpleNamespace(_navigate_step=lambda s, target: target)
        s = GameState(map_id=773, map_bank=3, map_num=5, player_x=8, player_y=19)
        self.assertEqual(vermilion_gym_step(h, s), (3, 5, 19, 23))
        s.player_x, s.player_y = 14, 26
        self.assertEqual(vermilion_gym_step(h, s), (9, 6))

    def test_switch_search_uses_neighbors_after_first_switch_and_resets_on_failure(self):
        h = SimpleNamespace(_surge_can_pending=7, _surge_can_before_first=False,
                            emulator=SimpleNamespace(field_controls_locked=lambda: False))
        s = GameState(map_id=2310, player_x=5, player_y=13,
                      story_flags={'surge_first_switch': True})
        surge_switch_step(h, s)
        self.assertEqual(h._surge_can_queue, [2, 6, 8, 12])
        h._surge_can_pending, h._surge_can_before_first = 2, True
        s.story_flags['surge_first_switch'] = False
        surge_switch_step(h, s)
        self.assertEqual(h._surge_can_queue, list(range(15)))

    def test_fossil_approach_survives_a_detour_and_ends_on_event(self):
        h = SimpleNamespace()
        s = GameState(map_id=259, map_bank=1, map_num=3, player_x=14, player_y=14,
                      story_flags={'mt_moon_fossil': False})
        self.assertTrue(needs_fossil_interaction(h, s))
        s.player_x, s.player_y = 20, 20
        self.assertTrue(needs_fossil_interaction(h, s))
        s.story_flags['mt_moon_fossil'] = True
        self.assertFalse(needs_fossil_interaction(h, s))

    def test_surge_plan_requires_training_for_a_low_level_party(self):
        s = GameState(map_id=0, player_x=0, player_y=0, badges=3,
                      party=[Pokemon(25, 20, 50, 50, moves=((98, 30),))])
        self.assertEqual(surge_counter(s)[2], 28)
        self.assertIn('underleveled', next_gym_readiness(s, True)['blockers'])
        self.assertIn('training_disabled', next_gym_readiness(s, False)['blockers'])

    def test_surge_ground_move_counter_and_empty_party(self):
        s = GameState(map_id=0, player_x=0, player_y=0,
                      party=[Pokemon(25, 30, 70, 70, moves=((98, 30),)),
                             Pokemon(50, 24, 50, 50, moves=((91, 10),))])
        self.assertEqual(surge_counter(s)[0], 1)
        self.assertEqual(surge_counter(s)[2], 26)
        s.party = []
        self.assertIsNone(surge_counter(s))

    def test_bill_completion_requires_ticket_not_room_or_help_flag(self):
        s = GameState(map_id=7680, player_x=7, player_y=8, map_bank=30, map_num=0, story_flags={'helped_bill': True})
        checker = TaskChecker.__new__(TaskChecker)
        task = Task(TaskType.TALK, 'Bill', '')
        self.assertFalse(checker._check_talk(task, s))
        s.story_flags['ss_ticket'] = True
        self.assertTrue(checker._check_talk(task, s))

    def test_bill_teleporter_stage_targets_pc(self):
        s = GameState(map_id=7680, map_bank=30, map_num=0, player_x=7, player_y=8)
        h = SimpleNamespace(state_reader=SimpleNamespace(read_object_events=lambda: []),
                            _navigate_step=lambda state, target: target)
        self.assertEqual(help_bill_step(h, s), (30, 0, 4, 6))

    def test_robbed_house_uses_north_exit(self):
        s = GameState(map_id=1793, player_x=3, player_y=6, map_bank=7, map_num=1)
        h = SimpleNamespace(_navigate_step=lambda state, target: target)
        self.assertEqual(rocket_step(h, s), (7, 1, 4, 1))

    def test_two_badges_do_not_report_misty_as_next_gym(self):
        r = next_gym_readiness(GameState(map_id=0, player_x=0, player_y=0, badges=3), True)
        self.assertEqual(r['leader'], 'Lt. Surge')
        self.assertFalse(r['ready'])
        self.assertEqual(r['blockers'], ['no_party'])


if __name__ == '__main__':
    unittest.main()
