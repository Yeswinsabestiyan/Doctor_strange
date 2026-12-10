"""Independent unit tests for each gesture and debounced event in gestures.py."""

from __future__ import annotations

import math
import random
import unittest

import numpy as np

from detector import HandDetection, compute_palm_center, compute_palm_size
from gestures import (
    CircleConfig,
    CircleDetector,
    GestureEventType,
    GestureRecognizer,
    GestureType,
    classify_gesture,
)


def make_pose(kind: str, scale: float = 100.0, offset: tuple[float, float] = (320.0, 320.0)) -> np.ndarray:
    """Build synthetic 21-keypoint poses for OPEN_PALM, FIST, PINCH, and POINT."""
    ox, oy = offset
    pts = np.zeros((21, 2), dtype=np.float32)

    # Wrist (0) and 4 MCP knuckles (5, 9, 13, 17)
    pts[0] = [ox, oy]
    pts[5] = [ox - 0.35 * scale, oy - 0.90 * scale]
    pts[9] = [ox, oy - 1.00 * scale]  # palm_size = 1.0 * scale
    pts[13] = [ox + 0.30 * scale, oy - 0.92 * scale]
    pts[17] = [ox + 0.58 * scale, oy - 0.78 * scale]

    def set_extended(base: int, dx: float) -> None:
        bx, by = pts[base]
        pts[base + 1] = [bx + dx * 0.15 * scale, by - 0.35 * scale]
        pts[base + 2] = [bx + dx * 0.25 * scale, by - 0.65 * scale]
        pts[base + 3] = [bx + dx * 0.32 * scale, by - 0.95 * scale]

    def set_curled(base: int) -> None:
        bx, by = pts[base]
        pts[base + 1] = [bx, by - 0.15 * scale]
        pts[base + 2] = [bx, by + 0.08 * scale]
        pts[base + 3] = [bx, by + 0.28 * scale]

    if kind == "OPEN_PALM":
        pts[1] = [ox - 0.32 * scale, oy - 0.25 * scale]
        pts[2] = [ox - 0.55 * scale, oy - 0.50 * scale]
        pts[3] = [ox - 0.78 * scale, oy - 0.72 * scale]
        pts[4] = [ox - 0.98 * scale, oy - 0.92 * scale]
        for base, dx in ((5, -0.3), (9, 0.0), (13, 0.25), (17, 0.45)):
            set_extended(base, dx)
    elif kind == "FIST":
        pts[1] = [ox - 0.22 * scale, oy - 0.25 * scale]
        pts[2] = [ox - 0.25 * scale, oy - 0.50 * scale]
        pts[3] = [ox - 0.05 * scale, oy - 0.62 * scale]
        pts[4] = [ox + 0.15 * scale, oy - 0.65 * scale]
        for base in (5, 9, 13, 17):
            set_curled(base)
    elif kind == "PINCH":
        # Thumb tip and index tip meet well above palm
        pinch_x, pinch_y = ox - 0.45 * scale, oy - 1.50 * scale
        pts[1] = [ox - 0.28 * scale, oy - 0.30 * scale]
        pts[2] = [ox - 0.42 * scale, oy - 0.65 * scale]
        pts[3] = [ox - 0.46 * scale, oy - 1.10 * scale]
        pts[4] = [pinch_x, pinch_y]

        pts[6] = [ox - 0.38 * scale, oy - 1.25 * scale]
        pts[7] = [ox - 0.42 * scale, oy - 1.42 * scale]
        pts[8] = [pinch_x + 0.05 * scale, pinch_y - 0.03 * scale]

        for base, dx in ((9, 0.0), (13, 0.25), (17, 0.45)):
            set_extended(base, dx)
    elif kind == "POINT":
        pts[1] = [ox - 0.24 * scale, oy - 0.25 * scale]
        pts[2] = [ox - 0.28 * scale, oy - 0.48 * scale]
        pts[3] = [ox - 0.12 * scale, oy - 0.60 * scale]
        pts[4] = [ox + 0.05 * scale, oy - 0.62 * scale]
        set_extended(5, -0.1)
        for base in (9, 13, 17):
            set_curled(base)
    else:
        raise ValueError(f"Unknown pose kind: {kind}")

    return pts


def wrap_detection(pts: np.ndarray, hand_id: int = 0) -> HandDetection:
    return HandDetection(
        hand_id=hand_id,
        keypoints=pts,
        raw_keypoints=pts,
        confidence=0.95,
        palm_center=compute_palm_center(pts),
        palm_size=compute_palm_size(pts),
    )


class TestGestures(unittest.TestCase):
    def test_individual_gestures_and_scale_invariance(self) -> None:
        for scale in (45.0, 100.0, 180.0):
            g_open, _ = classify_gesture(make_pose("OPEN_PALM", scale=scale))
            g_fist, _ = classify_gesture(make_pose("FIST", scale=scale))
            g_pinch, pinch_d = classify_gesture(make_pose("PINCH", scale=scale))
            g_point, _ = classify_gesture(make_pose("POINT", scale=scale))

            self.assertEqual(g_open, GestureType.OPEN_PALM)
            self.assertEqual(g_fist, GestureType.FIST)
            self.assertEqual(g_pinch, GestureType.PINCH)
            self.assertLess(pinch_d, 0.42)
            self.assertEqual(g_point, GestureType.POINT)

    def test_debounce_and_all_events(self) -> None:
        rec = GestureRecognizer(debounce_frames=3, missing_reset_frames=3)

        # Single glitch frame must NOT trigger PALM_OPEN
        _, evs = rec.update([wrap_detection(make_pose("OPEN_PALM"))])
        self.assertEqual(evs, [])
        _, evs = rec.update([wrap_detection(make_pose("OPEN_PALM"))])
        self.assertEqual(evs, [])
        # 3rd consecutive frame confirms PALM_OPEN
        states, evs = rec.update([wrap_detection(make_pose("OPEN_PALM"))])
        self.assertEqual([e.event_type for e in evs], [GestureEventType.PALM_OPEN])
        self.assertEqual(states[0].confirmed_gesture, GestureType.OPEN_PALM)

        # Transition to FIST after 3 frames
        for _ in range(2):
            _, evs = rec.update([wrap_detection(make_pose("FIST"))])
            self.assertEqual(evs, [])
        _, evs = rec.update([wrap_detection(make_pose("FIST"))])
        self.assertEqual([e.event_type for e in evs], [GestureEventType.FIST])

        # Transition to PINCH -> PINCH_START, then PINCH_HOLD, then POINT -> PINCH_END + POINT_START
        for _ in range(2):
            rec.update([wrap_detection(make_pose("PINCH"))])
        _, evs = rec.update([wrap_detection(make_pose("PINCH"))])
        self.assertEqual([e.event_type for e in evs], [GestureEventType.PINCH_START])

        _, evs = rec.update([wrap_detection(make_pose("PINCH"))])
        self.assertEqual([e.event_type for e in evs], [GestureEventType.PINCH_HOLD])

        for _ in range(2):
            _, evs = rec.update([wrap_detection(make_pose("POINT"))])
            # Still holding PINCH until debounced out
            self.assertEqual([e.event_type for e in evs], [GestureEventType.PINCH_HOLD])

        _, evs = rec.update([wrap_detection(make_pose("POINT"))])
        self.assertEqual(
            [e.event_type for e in evs],
            [GestureEventType.PINCH_END, GestureEventType.POINT_START],
        )

        # Missing hand for 3 frames emits POINT_END
        for _ in range(2):
            _, evs = rec.update([])
            self.assertEqual(evs, [])
        _, evs = rec.update([])
        self.assertEqual([e.event_type for e in evs], [GestureEventType.POINT_END])

    def test_circle_detector_successful_circles_and_distance_normalization(self) -> None:
        for palm_size, radius, direction in (
            (50.0, 55.0, 1.0),
            (120.0, 130.0, -1.0),
        ):
            detector = CircleDetector()
            cx, cy = 320.0, 240.0
            matches = []
            # 24 points spanning full 360 degrees
            for i in range(24):
                theta = direction * (i / 23.0) * (2.0 * math.pi)
                pt = (cx + radius * math.cos(theta), cy + radius * math.sin(theta))
                m = detector.update(pt, palm_size=palm_size, is_pointing=True)
                if m is not None:
                    matches.append(m)

            self.assertEqual(len(matches), 1, "Same circle must trigger exactly once")
            match = matches[0]
            self.assertAlmostEqual(match.center[0], cx, delta=radius * 0.25)
            self.assertAlmostEqual(match.center[1], cy, delta=radius * 0.25)
            self.assertAlmostEqual(match.radius, radius, delta=radius * 0.25)
            self.assertGreaterEqual(match.circularity, 0.72)

    def test_circle_detector_handles_leading_straight_approach_and_no_retrigger(self) -> None:
        cfg = CircleConfig(cooldown_frames=10)
        detector = CircleDetector(config=cfg)

        # Straight approach before starting the circle
        for i in range(8):
            self.assertIsNone(detector.update((100.0 + i * 15.0, 240.0), palm_size=80.0))

        # Draw a full circle + extra half-circle tail; should trigger only ONCE
        cx, cy, r = 320.0, 240.0, 80.0
        matches = []
        for i in range(32):
            theta = (i / 22.0) * (2.0 * math.pi)
            m = detector.update((cx + r * math.cos(theta), cy + r * math.sin(theta)), palm_size=80.0)
            if m is not None:
                matches.append(m)
        self.assertEqual(len(matches), 1)

    def test_circle_detector_rejects_incomplete_circle(self) -> None:
        detector = CircleDetector()
        cx, cy, r = 320.0, 240.0, 90.0
        # Only 180-degree half-circle arc
        for i in range(20):
            theta = (i / 19.0) * math.pi
            m = detector.update((cx + r * math.cos(theta), cy + r * math.sin(theta)), palm_size=80.0)
            self.assertIsNone(m)

    def test_circle_detector_rejects_straight_line_movement(self) -> None:
        detector = CircleDetector()
        for i in range(30):
            m = detector.update((80.0 + i * 16.0, 120.0 + i * 8.0), palm_size=80.0)
            self.assertIsNone(m)

    def test_circle_detector_rejects_random_movement(self) -> None:
        detector = CircleDetector()
        rng = random.Random(42)
        x, y = 320.0, 240.0
        for _ in range(40):
            x += rng.uniform(-35.0, 35.0)
            y += rng.uniform(-35.0, 35.0)
            m = detector.update((x, y), palm_size=80.0)
            self.assertIsNone(m)

    def test_circle_recognizer_integration_and_configurable_thresholds(self) -> None:
        strict_cfg = CircleConfig(min_radius_norm=1.2, circularity_threshold=0.85)
        rec = GestureRecognizer(debounce_frames=3, circle_config=strict_cfg)

        # Small circle (radius 60, palm_size 80 -> 0.75 < 1.2) should be rejected
        for i in range(24):
            theta = (i / 23.0) * (2.0 * math.pi)
            cx_h = 320.0 + 60.0 * math.cos(theta)
            cy_h = 240.0 + 60.0 * math.sin(theta)
            pose = make_pose("POINT", scale=80.0, offset=(cx_h, cy_h))
            _, evs = rec.update([wrap_detection(pose)])
            self.assertNotIn(GestureEventType.CIRCLE_COMPLETE, [e.event_type for e in evs])

        # Larger circle (radius 110, palm_size 80 -> 1.375 >= 1.2) should trigger CIRCLE_COMPLETE
        rec.reset()
        circle_events = []
        for i in range(28):
            theta = (i / 23.0) * (2.0 * math.pi)
            cx_h = 320.0 + 110.0 * math.cos(theta)
            cy_h = 240.0 + 110.0 * math.sin(theta)
            pose = make_pose("POINT", scale=80.0, offset=(cx_h, cy_h))
            _, evs = rec.update([wrap_detection(pose)])
            circle_events.extend(e for e in evs if e.event_type == GestureEventType.CIRCLE_COMPLETE)

        self.assertEqual(len(circle_events), 1)
        self.assertIsNotNone(circle_events[0].circle_center)
        self.assertIsNotNone(circle_events[0].circle_radius)


if __name__ == "__main__":
    unittest.main()
