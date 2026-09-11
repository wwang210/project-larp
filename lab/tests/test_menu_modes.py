import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.emulator import Emulator
from tesserack.harness import Harness
from tesserack.state import GameState, Pokemon


class MenuModeTests(unittest.TestCase):
    def test_only_battle_send_out_menu_is_a_forced_replacement(self):
        e = Emulator.__new__(Emulator)
        for callback, menu_type, action, expected in (
                (0x0811EBA1, 1, 1, True), (0x0811EBA1, 0, 1, False),
                (0x0811EBA1, 1, 0, False), (0x0811EBA1, 1, 3, False),
                (0x080565B5, 1, 1, False)):
            e.read_u32 = lambda _, cb=callback: cb
            e.read_memory = lambda addr, t=menu_type, a=action: t if addr == 0x0203B0A8 else a
            self.assertEqual(e.forced_switch_pending(), expected)

    def test_forced_replacement_bypasses_a_previous_watchdog_attempt(self):
        s = GameState(map_id=812, map_bank=3, map_num=44, player_x=27, player_y=6,
                      in_battle=True, party=[Pokemon(25, 29, 0, 68), Pokemon(56, 15, 37, 37)])
        h = Harness.__new__(Harness)
        h._nav_planner = SimpleNamespace(set_target=lambda *args: None)
        h._fs_fired_this_battle = True
        h._battle_stale = True
        sent = []
        h.emulator = SimpleNamespace(forced_switch_pending=lambda: True,
                                      send_out_healthy=lambda hp: sent.append(hp()))
        h.state_reader = SimpleNamespace(read=lambda: s)
        self.assertIs(h._navigate_step(s, (3, 44)), s)
        self.assertEqual(sent, [[0, 37]])

    def test_cut_refuses_full_movesets_without_pressing_buttons(self):
        e = Emulator.__new__(Emulator)
        s = GameState(map_id=0, player_x=0, player_y=0, items={339: 1},
                      party=[Pokemon(4, 20, 46, 46, moves=((10,35),(108,20),(52,25),(232,35)))])
        e.press = lambda *args, **kwargs: self.fail('must not touch a full moveset')
        self.assertFalse(e.teach_cut_empty_slot(lambda: s))


if __name__ == '__main__':
    unittest.main()
