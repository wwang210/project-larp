import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.battle import choose_move_index
from tesserack.state import Addresses, StateReader


class DisabledMoveTests(unittest.TestCase):
    def test_disabled_damage_move_is_excluded_from_scoring_and_ko(self):
        moves = ((10, 31), (43, 30), (67, 20), (2, 20))
        self.assertEqual(choose_move_index(moves, ('fighting',), ('poison',)), 0)
        for hp in (1, 29):
            self.assertNotEqual(choose_move_index(
                moves, ('fighting',), ('poison',), 14, hp, disabled_move=10), 0)

    def test_fallback_uses_legal_status_move(self):
        self.assertEqual(choose_move_index(((10, 20), (43, 30)), (), (),
                                          disabled_move=10), 1)

    def test_clearing_disable_restores_move(self):
        moves = ((52, 20), (10, 20))
        self.assertEqual(choose_move_index(moves, ('fire',), (), disabled_move=52), 1)
        self.assertEqual(choose_move_index(moves, ('fire',), (), disabled_move=0), 0)

    def setUp(self):
        self.mem = {0x030030F0 + 0x439: 2, Addresses.BATTLERS_COUNT: 2,
                    Addresses.BATTLER_POSITIONS: 0, Addresses.BATTLER_POSITIONS + 1: 1,
                    Addresses.BATTLER_PARTY_INDEXES: 2,
                    Addresses.DISABLE_STRUCTS + 4: 52,
                    Addresses.DISABLE_STRUCTS + 0x0B: 0x54}
        self.reader = StateReader.__new__(StateReader)
        self.reader.emu = SimpleNamespace(
            read_memory=lambda a: self.mem.get(a, 0),
            read_u16=lambda a: self.mem.get(a, 0) | self.mem.get(a + 1, 0) << 8)

    def test_restriction_belongs_to_active_party_member(self):
        self.assertEqual(self.reader.read_disabled_move(2), 52)
        self.assertEqual(self.reader.read_disabled_move(0), 0)

    def test_expired_timer_and_field_mode_ignore_stale_move(self):
        self.mem[Addresses.DISABLE_STRUCTS + 0x0B] = 0x50
        self.assertEqual(self.reader.read_disabled_move(2), 0)
        self.mem[Addresses.DISABLE_STRUCTS + 0x0B] = 0x54
        self.mem[0x030030F0 + 0x439] = 0
        self.assertEqual(self.reader.read_disabled_move(2), 0)

    def test_opponent_restriction_is_not_applied_to_player(self):
        self.mem[Addresses.BATTLER_POSITIONS] = 1
        self.assertEqual(self.reader.read_disabled_move(2), 0)


if __name__ == '__main__':
    unittest.main()
