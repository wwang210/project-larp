import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
from profile_instrumented_run import center_excursions, stationary_spans


def transition(step, source, dest):
    return dict(step=step, source=dict(bank=source[0], number=source[1]),
                destination=dict(bank=dest[0], number=dest[1]))


class ProfileTests(unittest.TestCase):
    def test_complete_center_trip_and_unfinished_trip(self):
        result = center_excursions([
            transition(10, (3, 22), (3, 3)),
            transition(20, (3, 3), (7, 3)),
            transition(25, (7, 3), (3, 3)),
            transition(40, (3, 3), (3, 22)),
            transition(50, (3, 22), (3, 3)),
            transition(60, (3, 3), (7, 3)),
        ], 65)
        self.assertEqual(result['complete_trip_steps'], 30)
        self.assertEqual(result['completed'][0]['center_steps'], 5)
        self.assertEqual(result['unfinished']['observed_steps'], 15)

    def test_region_changes_and_non_center_returns_are_not_healing_trips(self):
        result = center_excursions([
            transition(2, (3, 22), (3, 22)),
            transition(10, (3, 22), (3, 3)),
            transition(20, (3, 3), (3, 22)),
        ], 20)
        self.assertEqual(result['completed'], [])
        self.assertIsNone(result['unfinished'])

    def test_stationary_periodic_records_do_not_split_spans(self):
        def event(step, x):
            return dict(step=step, location=dict(bank=1, number=2, x=x, y=0))
        spans = stationary_spans([event(0, 1), event(100, 1), event(120, 2)], event(125, 2))
        self.assertEqual([s['steps'] for s in spans], [120, 5])


if __name__ == '__main__':
    unittest.main()
