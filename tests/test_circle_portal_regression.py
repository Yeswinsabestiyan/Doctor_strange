"""End-to-end headless regression tests for circle/portal, shield, and Mirror Dimension."""

from __future__ import annotations

import math
import unittest

from effects import EffectsManager
from gestures import GestureEventType, GestureRecognizer
from pose_classifier import MysticSpell
from tests.test_gestures import make_pose, wrap_detection
from tests.test_pose_classifier import make_mystic_pose, wrap_hand


class TestCirclePortalRegression(unittest.TestCase):
    def test_circle_portal_across_15_and_30_fps_and_durations(self) -> None:
        radius = 110.0
        palm_scale = 90.0
        cx, cy = 320.0, 240.0

        for fps in (15, 30):
            for duration in (0.9, 1.4, 2.0):
                with self.subTest(fps=fps, duration=duration):
                    rec = GestureRecognizer(debounce_frames=3)
                    fx = EffectsManager()
                    dt = 1.0 / fps
                    n_frames = int(round(duration * fps))
                    t = 1.0
                    circle_fired = False

                    for i in range(n_frames + 2):
                        t += dt
                        theta = (i / max(n_frames, 1)) * math.tau
                        offset = (cx + radius * math.cos(theta), cy + radius * math.sin(theta))
                        det = wrap_detection(make_pose("POINT", scale=palm_scale, offset=offset), hand_id=0)
                        states, evs = rec.update([det], timestamp=t)
                        fx.update(dt, states, evs)
                        if any(ev.event_type == GestureEventType.CIRCLE_COMPLETE for ev in evs):
                            circle_fired = True

                    self.assertTrue(circle_fired, f"CIRCLE_COMPLETE did not fire at {fps} fps, {duration}s")
                    self.assertTrue(fx.has_active_portal(), f"Portal not active at {fps} fps, {duration}s")

    def test_open_palm_shield_and_mirror_dimension_still_work(self) -> None:
        rec = GestureRecognizer(debounce_frames=3)
        fx = EffectsManager()
        t = 1.0

        # Open palm activates MandalaShield
        palm_det = wrap_detection(make_pose("OPEN_PALM", scale=90.0, offset=(320.0, 250.0)), hand_id=0)
        for _ in range(5):
            t += 0.04
            states, evs = rec.update([palm_det], timestamp=t)
            fx.update(0.04, states, evs)
        self.assertTrue(fx._hand_effects[0].shield.fade.active)

        # Two-hand Mirror Dimension pose activates MirrorDimensionEffect
        left = wrap_hand(make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(280.0, 310.0), hand_side=1.0), hand_id=0)
        right = wrap_hand(make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(360.0, 310.0), hand_side=-1.0), hand_id=1)
        for _ in range(5):
            t += 0.04
            states, evs = rec.update([left, right], timestamp=t)
            fx.update(0.04, states, evs)
        self.assertEqual(rec.active_spell, MysticSpell.MIRROR_DIMENSION)
        self.assertTrue(fx.mirror_dimension.fade.active)


if __name__ == "__main__":
    unittest.main()
