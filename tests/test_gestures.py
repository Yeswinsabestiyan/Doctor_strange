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
        cfg = CircleConfig(cooldown_sec=0.60)
        detector = CircleDetector(config=cfg)

        # Straight approach before starting the circle
        t = 0.0
        for i in range(8):
            t += 0.05
            self.assertIsNone(detector.update((100.0 + i * 15.0, 240.0), palm_size=80.0, timestamp=t))

        # Draw a full circle + extra half-circle tail; should trigger only ONCE
        cx, cy, r = 320.0, 240.0, 80.0
        matches = []
        for i in range(32):
            t += 0.015
            theta = (i / 22.0) * (2.0 * math.pi)
            m = detector.update(
                (cx + r * math.cos(theta), cy + r * math.sin(theta)),
                palm_size=80.0,
                timestamp=t,
            )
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
        for seed in range(25):
            detector = CircleDetector()
            rng = random.Random(seed)
            x, y = 320.0, 240.0
            for _ in range(40):
                x += rng.uniform(-35.0, 35.0)
                y += rng.uniform(-35.0, 35.0)
                m = detector.update((x, y), palm_size=80.0)
                self.assertIsNone(m, f"Random walk seed={seed} triggered false circle")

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

    def test_realistic_low_fps_elliptical_circle_and_gap_tolerance(self) -> None:
        # Simulate ~14 FPS webcam (11 frames) with a 1.35:1 elliptical human hand circle
        # AND a 2-frame detection/POINT gap mid-circle.
        rec = GestureRecognizer(debounce_frames=3, missing_reset_frames=5)
        cx, cy = 320.0, 240.0
        rx, ry = 105.0, 78.0
        circle_events = []
        mid_progress = []

        for i in range(13):
            if i in (5, 6):
                # 2-frame lost detection gap mid-circle should NOT wipe trajectory
                states, evs = rec.update([])
                continue
            theta = (i / 12.0) * (2.0 * math.pi)
            hx = cx + rx * math.cos(theta)
            hy = cy + ry * math.sin(theta)
            pose = make_pose("POINT", scale=85.0, offset=(hx, hy))
            states, evs = rec.update([wrap_detection(pose)])
            if states:
                mid_progress.append(states[0].circle_progress)
            circle_events.extend(e for e in evs if e.event_type == GestureEventType.CIRCLE_COMPLETE)

        self.assertEqual(len(circle_events), 1)
        self.assertTrue(any(0.15 < p < 1.0 for p in mid_progress))

    def test_foreshortened_point_and_reset_reason_on_switch(self) -> None:
        pose = make_pose("POINT", scale=90.0, offset=(320.0, 280.0))
        # Foreshorten index finger toward camera (shorter 2D projection)
        pose[6] = [312.0, 182.0]
        pose[7] = [310.0, 174.0]
        pose[8] = [308.0, 165.0]
        g, _ = classify_gesture(pose)
        self.assertEqual(g, GestureType.POINT)

        # Switching to OPEN_PALM mid-circle sets a clear reset reason
        rec = GestureRecognizer(debounce_frames=3)
        for i in range(6):
            theta = (i / 12.0) * math.pi
            p = make_pose("POINT", scale=85.0, offset=(320.0 + 90 * math.cos(theta), 240.0 + 90 * math.sin(theta)))
            rec.update([wrap_detection(p)])

        reset_reasons = []
        for _ in range(3):
            states, _ = rec.update([wrap_detection(make_pose("OPEN_PALM", scale=85.0))])
            if states and states[0].circle_reset_reason:
                reset_reasons.append(states[0].circle_reset_reason)
        self.assertTrue(any("OPEN_PALM" in r for r in reset_reasons))

    def test_sensitivity_presets(self) -> None:
        strict = CircleConfig.from_sensitivity("strict")
        balanced = CircleConfig.from_sensitivity("balanced")
        forgiving = CircleConfig.from_sensitivity("forgiving")
        self.assertGreater(strict.circularity_threshold, balanced.circularity_threshold)
        self.assertGreater(balanced.circularity_threshold, forgiving.circularity_threshold)
        self.assertGreater(strict.completion_angle_rad, forgiving.completion_angle_rad)

    def test_time_based_circle_across_fps_and_drawing_speeds(self) -> None:
        # 10 FPS (1.0s), 17 FPS (1.2s), 60 FPS (1.0s), and slow 2.1s circle all succeed
        for fps, duration_sec in ((10, 1.0), (17, 1.2), (60, 1.0), (15, 2.1)):
            detector = CircleDetector()
            total_frames = int(round(fps * duration_sec))
            dt = duration_sec / total_frames
            matches = []
            for i in range(total_frames):
                t = 100.0 + i * dt
                theta = (i / max(total_frames - 1, 1)) * (2.0 * math.pi)
                pt = (320.0 + 95.0 * math.cos(theta), 240.0 + 80.0 * math.sin(theta))
                m = detector.update(pt, palm_size=80.0, is_pointing=True, timestamp=t)
                if m is not None:
                    matches.append(m)
            self.assertEqual(
                len(matches),
                1,
                f"Expected circle at fps={fps}, duration={duration_sec}s",
            )

    def test_time_based_trajectory_expiry(self) -> None:
        cfg = CircleConfig(trajectory_window_sec=2.5)
        detector = CircleDetector(config=cfg)
        # First half of circle drawn at t=0.0..0.5
        for i in range(6):
            theta = (i / 10.0) * math.pi
            detector.update(
                (320.0 + 90.0 * math.cos(theta), 240.0 + 90.0 * math.sin(theta)),
                palm_size=80.0,
                is_pointing=True,
                timestamp=i * 0.1,
            )
        self.assertEqual(len(detector.trajectory), 6)
        # Long pause > 2.5s expires old samples
        detector.update((410.0, 240.0), palm_size=80.0, is_pointing=True, timestamp=4.0)
        self.assertEqual(len(detector.trajectory), 1)

    def test_gesture_grace_period_and_flicker_tolerance(self) -> None:
        rec = GestureRecognizer(debounce_frames=4, missing_reset_frames=6)
        cx, cy, rx, ry = 320.0, 240.0, 100.0, 82.0
        circle_events = []
        t = 10.0

        for i in range(18):
            t += 0.06  # ~16.7 FPS
            theta = (i / 17.0) * (2.0 * math.pi)
            pose = make_pose("POINT", scale=85.0, offset=(cx + rx * math.cos(theta), cy + ry * math.sin(theta)))

            # Simulate brief gesture flicker: NONE at i=6..7 and PINCH at i=10..11
            if i in (6, 7):
                pose = make_pose("OPEN_PALM", scale=85.0, offset=(cx + rx * math.cos(theta), cy + ry * math.sin(theta)))
                # Break one finger so it classifies as NONE rather than OPEN_PALM
                pose[12] = pose[10]
            elif i in (10, 11):
                pose = make_pose("PINCH", scale=85.0, offset=(cx + rx * math.cos(theta), cy + ry * math.sin(theta)))

            states, evs = rec.update([wrap_detection(pose)], timestamp=t)
            circle_events.extend(e for e in evs if e.event_type == GestureEventType.CIRCLE_COMPLETE)

        self.assertEqual(len(circle_events), 1)

        # Exceeding grace period (>0.35s) clears the trail cleanly
        rec.reset()
        t = 20.0
        for i in range(5):
            t += 0.06
            theta = (i / 14.0) * math.pi
            pose = make_pose("POINT", scale=85.0, offset=(cx + rx * math.cos(theta), cy + ry * math.sin(theta)))
            rec.update([wrap_detection(pose)], timestamp=t)
        self.assertGreaterEqual(len(rec._tracks[0].circle_detector.trajectory), 4)

        # 0.50s of PINCH (> 0.35s grace) resets trail
        pinch_pose = make_pose("PINCH", scale=85.0)
        for _ in range(10):
            t += 0.06
            states, _ = rec.update([wrap_detection(pinch_pose)], timestamp=t)
        self.assertEqual(len(states[0].circle_trajectory), 0)
        self.assertIsNotNone(states[0].circle_reset_reason)

    def test_tolerant_point_while_circle_tracking_active(self) -> None:
        pose = make_pose("POINT", scale=90.0, offset=(320.0, 260.0))
        # Foreshorten index toward camera (both PIP and TIP closer to wrist) & relax middle slightly
        pose[6] = [295.0, 168.0]
        pose[7] = [296.0, 155.0]
        pose[8] = [297.0, 144.0]  # tip_wrist ~1.31 (> 1.08), pip_wrist ~1.06
        pose[12] = [322.0, 158.0]  # middle tip_wrist ~1.13 (< 1.62 and < 1.31/1.08)
        g_active, _ = classify_gesture(pose, circle_tracking_active=True)
        self.assertEqual(g_active, GestureType.POINT)

    def test_one_euro_filter_untimestamped_and_timestamped(self) -> None:
        from filters import OneEuroFilter

        f_no_ts = OneEuroFilter(freq=30.0, min_cutoff=1.0, beta=0.01)
        self.assertEqual(f_no_ts.filter(0.0), 0.0)
        out = f_no_ts.filter(10.0)
        self.assertGreater(out, 0.0)
        self.assertLess(out, 10.0)

        f_ts = OneEuroFilter(freq=30.0, min_cutoff=1.0, beta=0.01)
        self.assertEqual(f_ts.filter(0.0, t=1.0), 0.0)
        out_ts = f_ts.filter(10.0, t=1.033)
        self.assertGreater(out_ts, 0.0)
        self.assertLess(out_ts, 10.0)

    def test_asymmetric_entry_exit_timing_and_smoothed_score_selection(self) -> None:
        from pose_classifier import MysticPoseClassifier, MysticSpell
        from tests.test_pose_classifier import make_mystic_pose, wrap_hand

        rec = GestureRecognizer(
            debounce_frames=3,
            entry_time_sec=0.10,
            exit_time_sec=0.25,
            score_ema_alpha=0.50,
            pose_classifier=MysticPoseClassifier(),
        )
        ward_hand = wrap_hand(make_mystic_pose("WARD_SEAL"))
        empty_hand = wrap_hand(make_mystic_pose("INCORRECT_THREE_FINGERS"))

        # Entry around ~100ms
        t = 1.0
        for _ in range(5):
            t += 0.04
            rec.update([ward_hand], timestamp=t)
        self.assertEqual(rec.active_spell, MysticSpell.WARD_SEAL)

        # Brief 120ms dropout (< 250ms exit_time_sec) must NOT exit active spell
        for _ in range(3):
            t += 0.04
            rec.update([empty_hand], timestamp=t)
        self.assertEqual(rec.active_spell, MysticSpell.WARD_SEAL)

        # Prolonged > 250ms NONE exits active spell
        for _ in range(8):
            t += 0.04
            rec.update([empty_hand], timestamp=t)
        self.assertEqual(rec.active_spell, MysticSpell.NONE)


if __name__ == "__main__":
    unittest.main()
