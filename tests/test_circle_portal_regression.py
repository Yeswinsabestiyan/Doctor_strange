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

    def test_pinch_bind_attached_then_circle_opens_portal(self) -> None:
        from effects.energy_string import BIND_DURATION, EnergyStringState

        rec = GestureRecognizer(debounce_frames=3)
        fx = EffectsManager()
        t = 1.0

        # 1. Pinch and pull
        pinch_det = wrap_detection(make_pose("PINCH", scale=90.0, offset=(260.0, 240.0)), hand_id=0)
        for _ in range(5):
            t += 0.04
            states, evs = rec.update([pinch_det], timestamp=t)
            fx.update(0.04, states, evs)
        self.assertEqual(fx._hand_effects[0].energy_string.state, EnergyStringState.SUMMONING)

        # 2. Release pinch and wait for BINDING -> ATTACHED
        none_det = wrap_detection(make_pose("POINT", scale=90.0, offset=(320.0, 240.0)), hand_id=0)
        # Transition out of PINCH (exit debounce ~0.25s)
        for _ in range(8):
            t += 0.04
            states, evs = rec.update([none_det], timestamp=t)
            fx.update(0.04, states, evs)
        for _ in range(int(round(BIND_DURATION / 0.04)) + 3):
            t += 0.04
            states, evs = rec.update([none_det], timestamp=t)
            fx.update(0.04, states, evs)
        self.assertEqual(fx._hand_effects[0].energy_string.state, EnergyStringState.ATTACHED)

        # 3. Draw a circle with the same hand while string is ATTACHED -> portal must open!
        cx, cy, radius = 320.0, 240.0, 110.0
        circle_fired = False
        for i in range(42):
            t += 1.0 / 30.0
            theta = (i / 40.0) * math.tau
            offset = (cx + radius * math.cos(theta), cy + radius * math.sin(theta))
            det = wrap_detection(make_pose("POINT", scale=90.0, offset=offset), hand_id=0)
            states, evs = rec.update([det], timestamp=t)
            fx.update(1.0 / 30.0, states, evs)
            if any(ev.event_type == GestureEventType.CIRCLE_COMPLETE for ev in evs):
                circle_fired = True

        self.assertTrue(circle_fired)
        self.assertTrue(fx.has_active_portal())


if __name__ == "__main__":
    unittest.main()
