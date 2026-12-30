import unittest

from crossing import CrossingCounter, side_of_line


class CrossingTests(unittest.TestCase):
    def setUp(self):
        self.counter = CrossingCounter((0, 0, 10, 0))

    def follow(self, *points):
        return [self.counter.update(1, x, y, i) for i, (x, y) in enumerate(points)]

    def test_touch_pause_and_turn_back(self):
        events = self.follow((5, -8), (5, 0), (5, -6), (5, 0), (5, 0), (5, 6))
        self.assertEqual(events, [None] * 5 + ["forward"])

    def test_margin_defers_noisy_crossing_and_allows_one_return(self):
        events = self.follow(*[(5, y) for y in (-8, 2, -1, 3, 4, -4, 8, -9)])
        self.assertEqual(events, [None] * 4 + ["forward", "reverse", None, None])
        self.assertEqual((self.counter.forward, self.counter.reverse), (1, 1))

    def test_start_in_margin_has_no_previous_side(self):
        self.assertEqual(self.follow((3, -1), (3, 5), (3, -5)), [None, None, "reverse"])

    def test_endpoints_are_inclusive_but_extensions_never_count(self):
        for x, expected in [(-1, None), (0, "forward"), (10, "forward"), (11, None)]:
            with self.subTest(x=x):
                self.counter.reset()
                self.assertEqual(self.follow((x, -8), (x, 8)), [None, expected])

    def test_interpolates_between_samples_for_oblique_gate(self):
        line = (0, 0, 10, 10)
        self.counter = CrossingCounter(line)
        self.assertEqual(side_of_line(line, 10, 0), -100)
        self.assertEqual(self.follow((11, -1), (-1, 11)), [None, "forward"])

    def test_margin_is_in_perpendicular_pixels(self):
        self.counter = CrossingCounter((0, 0, 1000, 1000))
        self.assertEqual(self.follow((5, 0), (5, 9), (5, 10)), [None, None, "forward"])

    def test_move_along_margin_uses_actual_intersection(self):
        self.assertEqual(self.follow((5, -6), (12, -1), (12, 1), (5, 6)), [None] * 4)
        self.counter.reset()
        events = self.follow((12, -6), (5, -1), (5, 1), (12, 6))
        self.assertEqual(events, [None] * 3 + ["forward"])

    def test_slide_on_line_uses_departure_point(self):
        self.counter = CrossingCounter((0, 0, 10, 0), margin=0)
        self.assertEqual(self.follow((3, -2), (3, 0), (12, 0), (12, 2)), [None] * 4)

    def test_last_crossing_before_confirmation_wins(self):
        events = self.follow((5, -5), (5, 1), (5, -1), (12, -1), (12, 1), (12, 5))
        self.assertEqual(events, [None] * 6)

    def test_independent_ids_and_reset(self):
        c = self.counter
        c.update(1, 5, 5, 0)
        c.update(2, 5, -5, 0)
        self.assertEqual(c.update(1, 5, -5, 1), "reverse")
        self.assertEqual(c.update(2, 5, 5, 1), "forward")
        c.reset()
        self.assertEqual((c.forward, c.reverse), (0, 0))
        self.assertIsNone(c.update(1, 5, 5, 0))
        self.assertEqual(c.update(1, 5, -5, 1), "reverse")

    def test_gap_breaks_path_but_preserves_deduplication(self):
        c = CrossingCounter((0, 0, 10, 0), max_gap=2)
        c.update(1, 5, -6, 0)
        self.assertIsNone(c.update(1, 5, 6, 3))
        self.assertEqual(c.update(1, 5, -6, 5), "reverse")
        self.assertIsNone(c.update(1, 5, 6, 9))
        self.assertIsNone(c.update(1, 5, -6, 10))
        self.assertEqual((c.forward, c.reverse), (0, 1))

    def test_reject_single_frame_jump_then_confirm_real_crossing(self):
        self.counter = CrossingCounter((0, 0, 10, 0), confirm_frames=2)
        events = self.follow(*[(5, y) for y in (-7, -8, 6, -6, 6, 7, -9, -7)])
        self.assertEqual(events, [None]*5 + ["forward", None, "reverse"])

    def test_confirmation_requires_adjacent_observations(self):
        c = CrossingCounter((0, 0, 10, 0), confirm_frames=2)
        for i, y in [(0, -8), (1, -8), (2, 5), (4, 6), (5, 1), (6, 6)]:
            self.assertIsNone(c.update(1, 5, y, i))
        self.assertEqual(c.update(1, 5, 8, 7), "forward")

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            CrossingCounter((5, 5, 5, 5))
        for kwargs in ({"margin": -1}, {"margin": float("nan")}, {"max_gap": 0}):
            with self.assertRaises(ValueError):
                CrossingCounter((0, 0, 10, 0), **kwargs)
