"""Gesture tests use the same image-to-canvas coordinate mapping as the desktop."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from local_app import App, Drag, check_shape, hit_test, view_points


class RegionEditorTests(unittest.TestCase):
    def setUp(self):
        app = self.app = App.__new__(App)
        app.video = Path("one.mp4")
        app.first = SimpleNamespace(size=(1001, 501))
        app.rect = (20, 80, 501, 251)
        app.points = [(0, 250), (1000, 250)]
        app.exclusion, app.region, app.overrides = [], [], {}
        app.changes = deque(maxlen=64)
        app.mode = Mock(get=lambda: "排除区")
        app.count_mode = Mock(get=lambda: "screen")
        app.custom = Mock(get=lambda: False)
        app.fresh, app.running, app.drag = True, False, None
        app.status, app.canvas = Mock(), Mock()
        app.render, app.enable_controls = Mock(), Mock()

    def gesture(self, origin, target=None):
        app = self.app
        app.click(SimpleNamespace(x=origin[0], y=origin[1]))
        point = target or origin
        event = SimpleNamespace(x=point[0], y=point[1])
        if target:
            app.drag_shape(event)
        app.release(event)

    def rectangle(self):
        self.gesture((70, 100), (170, 200))
        return [(100, 40), (300, 40), (300, 240), (100, 240)]

    def test_rectangle_rejects_letterboxing_and_respects_display_scale(self):
        self.gesture((70, 66), (170, 200))
        self.assertEqual(self.app.exclusion, [])
        expected = self.rectangle()
        self.assertEqual(self.app.default_gate["exclude_roi"], expected)
        self.assertEqual(view_points(expected, self.app.first.size, self.app.rect)[0], (70, 100))
        self.assertEqual(len(self.app.changes), 1)
        self.app.undo()
        self.assertEqual(self.app.default_gate["exclude_roi"], [])

    def test_move_clamps_whole_outline_and_undo_restores_previous_geometry(self):
        app = self.app
        expected = self.rectangle()
        self.gesture((120, 150), (-50, 580))
        self.assertEqual(app.exclusion, [(0, 300), (200, 300), (200, 500), (0, 500)])
        app.undo()
        self.assertEqual(app.exclusion, expected)
        self.gesture((70, 100), (59, 90))
        self.assertEqual(app.exclusion, [(78, 20), *expected[1:]])
        app.undo()
        self.assertEqual(app.exclusion, expected)

    def test_invalid_release_and_cancel_preserve_model_without_extra_undo(self):
        app = self.app
        expected = self.rectangle()
        self.gesture((70, 100), (170, 200))
        self.assertEqual(app.exclusion, expected)
        app.click(SimpleNamespace(x=120, y=150))
        app.drag_shape(SimpleNamespace(x=140, y=170))
        self.assertNotEqual(app.drag_preview, app.exclusion)
        self.assertEqual(app.default_gate["exclude_roi"], expected)
        app.cancel_drag()
        app.release(SimpleNamespace(x=140, y=170))
        self.assertEqual(app.exclusion, expected)
        self.assertEqual(len(app.changes), 1)
        with self.assertRaises(ValueError):
            check_shape([(1, 1), (9, 9), (9, 1), (1, 9)], True)

    def test_per_clip_edits_do_not_modify_the_shared_gate(self):
        app = self.app
        expected = self.rectangle()
        app.custom = Mock(get=lambda: True)
        app.reset_editor()
        self.gesture((120, 100), (135, 110))
        modified = [(x+30, y+20) for x, y in expected]
        self.assertEqual(app.overrides[str(app.video)]["exclude_roi"], modified)
        self.assertEqual(app.default_gate["exclude_roi"], expected)
        self.assertEqual(len(app.changes), 1)

    def test_clicks_still_add_points_while_drags_edit_once(self):
        app = self.app
        app.mode = Mock(get=lambda: "有效区")
        for p in ((70, 100), (170, 100), (170, 200), (70, 200)):
            self.gesture(p)
        self.assertEqual(len(app.region), 4)
        self.assertEqual(app.exclusion, [])
        self.gesture((170, 200), (167, 195))
        self.assertEqual(len(app.region), 4)
        self.assertEqual(len(app.changes), 5)
        app.running = True
        self.gesture((170, 200), (180, 195))
        app.undo()
        self.assertEqual(len(app.changes), 5)

    def test_line_segments_move_and_handles_take_precedence(self):
        self.assertEqual(hit_test([(1, 2), (100, 2)], (5, 4), False), 0)
        self.assertEqual(hit_test([(1, 2), (100, 2)], (50, 4), False), "move")
        drag = Drag((50, 2), "move", [(0, 2), (100, 2)], (0, 0, 101, 51))
        self.assertEqual(drag.preview((60, 8), (101, 51)), [(0, 8), (100, 8)])
