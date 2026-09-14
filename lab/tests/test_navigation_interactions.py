import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.frontier import FrontierPlanner
from tesserack.state import GameState, Addresses


class Reader:
    def __init__(self):
        self.locked = False
        self.objects = [(1, 1, 1)]
        self.emu = SimpleNamespace(navigation_ui_active=lambda: self.locked, step=lambda _: None)
    def read_walkable_grid(self):
        return {(0, 1), (1, 1), (2, 1), (0, 2)}, 3 + 2*Addresses.MAP_OFFSET, 3 + 2*Addresses.MAP_OFFSET
    def read_connections(self): return []
    def read_warps(self): return []
    def read_object_events(self): return self.objects
    def read_player_facing(self): return 'right'


class InteractionTests(unittest.TestCase):
    def test_geometry_refresh_only_invalidates_changed_map(self):
        p = FrontierPlanner()
        p._grid_cache = {(9, 6): frozenset({(1, 1)}), (3, 5): frozenset({(2, 2)})}
        p._blocked = {(9, 6, 1, 1, 'up'), (3, 5, 2, 2, 'left')}
        p.invalidate_geometry(9, 6)
        self.assertNotIn((9, 6), p._grid_cache)
        self.assertIn((3, 5), p._grid_cache)
        self.assertEqual(p._blocked, {(3, 5, 2, 2, 'left')})

    def setUp(self):
        self.reader = Reader()
        self.planner = FrontierPlanner()
        self.planner.set_target(3, 0, 2, 1)
        self.state = GameState(map_id=768, map_bank=3, map_num=0, player_x=0, player_y=1)

    def finish_conversation(self):
        self.assertEqual(self.planner.act(self.state, self.reader), 'a')
        self.reader.locked = True
        self.assertIsNone(self.planner.act(self.state, self.reader))
        self.reader.locked = False

    def test_closed_unchanged_conversation_is_not_reopened(self):
        self.finish_conversation()
        self.assertNotEqual(self.planner.act(self.state, self.reader), 'a')
        self.assertIn((1, 1), self.planner._exhausted_interactions)

    def test_story_progress_allows_a_new_interaction(self):
        self.finish_conversation()
        self.planner.act(self.state, self.reader)
        self.state.story_flags['new_event'] = True
        self.assertEqual(self.planner.act(self.state, self.reader), 'a')

    def test_moved_npc_does_not_leave_a_phantom_wall(self):
        self.finish_conversation()
        self.planner.act(self.state, self.reader)
        self.reader.objects = []
        self.assertEqual(self.planner.act(self.state, self.reader), 'right')

    def test_failed_press_without_dialogue_is_not_exhausted(self):
        self.assertEqual(self.planner.act(self.state, self.reader), 'a')
        self.assertEqual(self.planner.act(self.state, self.reader), 'a')
        self.assertFalse(self.planner._exhausted_interactions)

    def map_target_with_blocker(self):
        self.reader.read_warps = lambda: [(30, 0, 2, 1), (3, 1, 0, 2)]
        self.planner.set_target(30, 0)

    def test_direct_destination_blocker_is_approached_before_unrelated_exit(self):
        self.map_target_with_blocker()
        self.assertEqual(self.planner.act(self.state, self.reader), 'a')

    def test_exhausted_direct_destination_blocker_allows_another_exit(self):
        self.map_target_with_blocker()
        self.finish_conversation()
        self.assertEqual(self.planner.act(self.state, self.reader), 'down')

    def test_direct_destination_uses_walkable_detour_before_interaction(self):
        self.map_target_with_blocker()
        self.reader.read_walkable_grid = lambda: (
            {(0, 1), (1, 1), (2, 1), (0, 0), (1, 0), (2, 0), (0, 2)},
            3 + 2*Addresses.MAP_OFFSET, 3 + 2*Addresses.MAP_OFFSET)
        self.assertEqual(self.planner.act(self.state, self.reader), 'up')


if __name__ == '__main__':
    unittest.main()
