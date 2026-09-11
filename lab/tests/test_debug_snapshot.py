import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.debug_snapshot import save_navigation, restore_navigation
from tesserack.frontier import FrontierPlanner


class SnapshotTests(unittest.TestCase):
    def test_runtime_roundtrip_retains_blocks_pending_exit_and_local_callback(self):
        planner = FrontierPlanner()
        planner._blocked.add((1, 2, 3, 4, 'up'))
        planner._pending = ((1, 2, 0), ('warp', 5))
        planner.save_cache = lambda: None
        original = SimpleNamespace(_nav_planner=planner, total_steps=200,
                                   _battle_sig_wd=(1, 2, 3), _nav_stuck_steps=8)
        restored_planner = FrontierPlanner()
        callback = lambda: 'local destination'
        restored_planner.save_cache = callback
        restored = SimpleNamespace(_nav_planner=restored_planner)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'runtime.json'
            save_navigation(original, path)
            restore_navigation(restored, path)
        self.assertEqual(restored_planner._blocked, planner._blocked)
        self.assertEqual(restored_planner._pending, planner._pending)
        self.assertEqual(restored._battle_sig_wd, (1, 2, 3))
        self.assertEqual(restored._nav_stuck_steps, 8)
        self.assertIs(restored_planner.save_cache, callback)


if __name__ == '__main__':
    unittest.main()
