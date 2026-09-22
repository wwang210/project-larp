import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tesserack.emulator import Emulator
from tesserack.harness import Harness


def task_data(state, learn=0, yes=0):
    data = [0] * 16
    data[0], data[6], data[7] = state, learn, yes
    return data


class FakeEvolutionEmulator:
    """Just enough of Emulator's memory surface for advance_evolution_scene."""
    advance_evolution_scene = Emulator.advance_evolution_scene
    evolution_scene_active = Emulator.evolution_scene_active
    evolution_key = staticmethod(Emulator.evolution_key)
    EVOLUTION_CB2 = Emulator.EVOLUTION_CB2
    EVOLUTION_TASK_FUNC = Emulator.EVOLUTION_TASK_FUNC
    TASKS = Emulator.TASKS
    TASK_SIZE = Emulator.TASK_SIZE

    def __init__(self, cb2, slot=None, data=None):
        self.mem = bytearray(0x10000)
        self._put(0x030030F4, cb2)
        if slot is not None:
            base = self.TASKS + slot * self.TASK_SIZE
            self._put(base, self.EVOLUTION_TASK_FUNC)
            self.mem[(base + 4) & 0xFFFF] = 1
            for k, v in enumerate(data):
                self.mem[(base + 8 + 2 * k) & 0xFFFF:(base + 10 + 2 * k) & 0xFFFF] = \
                    (v & 0xFFFF).to_bytes(2, 'little')
        self.presses = []

    def _put(self, addr, value):
        self.mem[addr & 0xFFFF:(addr & 0xFFFF) + 4] = value.to_bytes(4, 'little')

    def read_u32(self, addr):
        return int.from_bytes(self.mem[addr & 0xFFFF:(addr & 0xFFFF) + 4], 'little')

    def read_memory(self, addr):
        return self.mem[addr & 0xFFFF]

    def read_memory_range(self, start, length):
        return bytes(self.mem[start & 0xFFFF:(start & 0xFFFF) + length])

    def press(self, key, *_):
        self.presses.append(key)

    def step(self, _):
        pass


class EvolutionKeyTests(unittest.TestCase):
    def test_sprite_cycle_never_gets_b(self):
        # EVOSTATE_WAIT_CYCLE_MON_SPRITE: held B here is the in-game cancel.
        self.assertEqual(Emulator.evolution_key(task_data(8)), 'a')

    def test_unknown_task_defaults_to_a(self):
        self.assertEqual(Emulator.evolution_key(None), 'a')

    def test_delete_move_prompt_answers_no(self):
        self.assertEqual(Emulator.evolution_key(task_data(22, learn=4, yes=5)), 'b')

    def test_stop_learning_prompt_answers_yes(self):
        self.assertEqual(Emulator.evolution_key(task_data(22, learn=4, yes=11)), 'a')


class AdvanceEvolutionSceneTests(unittest.TestCase):
    def test_inactive_scene_presses_nothing(self):
        emu = FakeEvolutionEmulator(cb2=0x080565B5)
        self.assertFalse(emu.advance_evolution_scene())
        self.assertEqual(emu.presses, [])

    def test_finds_task_in_any_slot(self):
        emu = FakeEvolutionEmulator(Emulator.EVOLUTION_CB2, slot=3,
                                    data=task_data(22, learn=4, yes=5))
        self.assertTrue(emu.advance_evolution_scene())
        self.assertEqual(emu.presses, ['b'])

    def test_frozen_capture_advances_with_a(self):
        # The exact task data read from seeds 7 and 42 at "stopped evolving!".
        emu = FakeEvolutionEmulator(Emulator.EVOLUTION_CB2, slot=0,
                                    data=[15, 4, 5, 129, 1, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0])
        self.assertTrue(emu.advance_evolution_scene())
        self.assertEqual(emu.presses, ['a'])


class HarnessEvolutionTests(unittest.TestCase):
    def harness(self, active):
        h = Harness.__new__(Harness)
        h.emulator = SimpleNamespace(evolution_scene_active=lambda: active,
                                     advance_evolution_scene=lambda: active)
        h.state_reader = SimpleNamespace(read=lambda: 'after')
        return h

    def test_battle_handler_never_flees_an_evolution(self):
        # Any other emulator call would raise AttributeError on the namespace.
        self.assertFalse(self.harness(True)._handle_battle(SimpleNamespace(in_battle=True)))

    def test_navigation_yields_to_the_evolution_scene(self):
        self.assertEqual(self.harness(True)._navigate_step(None, (1, 3)), 'after')

    def test_no_scene_means_no_evolution_step(self):
        self.assertIsNone(self.harness(False)._evolution_step())


if __name__ == '__main__':
    unittest.main()
