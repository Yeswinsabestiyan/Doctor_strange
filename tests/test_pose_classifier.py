"""Unit tests for the 21-keypoint MysticPoseClassifier (staged verification)."""

from __future__ import annotations

import unittest

import numpy as np

from detector import HandDetection, compute_palm_center, compute_palm_size
from effects import EffectsManager
from gestures import GestureEventType, GestureRecognizer
from pose_classifier import MysticPoseClassifier, MysticSpell


def make_mystic_pose(
    kind: str,
    scale: float = 100.0,
    offset: tuple[float, float] = (320.0, 320.0),
    hand_side: float = 1.0,
) -> np.ndarray:
    """Build synthetic 21-keypoint hand poses matching the 6 Mystic Hand Gestures & Seals."""
    ox, oy = offset
    pts = np.zeros((21, 2), dtype=np.float32)

    def set_finger_up(base: int, dx: float = 0.0, length: float = 0.95) -> None:
        bx, by = pts[base]
        pts[base + 1] = [bx + dx * 0.30 * scale, by - length * 0.35 * scale]
        pts[base + 2] = [bx + dx * 0.65 * scale, by - length * 0.68 * scale]
        pts[base + 3] = [bx + dx * 1.00 * scale, by - length * 1.00 * scale]

    def set_finger_right(base: int, dy: float = 0.0, length: float = 0.95) -> None:
        bx, by = pts[base]
        pts[base + 1] = [bx + length * 0.35 * scale, by + dy * 0.30 * scale]
        pts[base + 2] = [bx + length * 0.68 * scale, by + dy * 0.65 * scale]
        pts[base + 3] = [bx + length * 1.00 * scale, by + dy * 1.00 * scale]

    def set_finger_curled_up(base: int) -> None:
        bx, by = pts[base]
        pts[base + 1] = [bx, by - 0.16 * scale]
        pts[base + 2] = [bx, by + 0.08 * scale]
        pts[base + 3] = [bx, by + 0.30 * scale]

    def set_finger_curled_right(base: int) -> None:
        bx, by = pts[base]
        pts[base + 1] = [bx + 0.16 * scale, by]
        pts[base + 2] = [bx - 0.06 * scale, by + 0.12 * scale]
        pts[base + 3] = [bx - 0.28 * scale, by + 0.18 * scale]

    if kind == "WARD_SEAL":
        # Upright palm: index + pinky straight up, middle + ring curled tightly, thumb tucked
        pts[0] = [ox, oy]
        pts[5] = [ox - 0.34 * scale, oy - 0.92 * scale]
        pts[9] = [ox, oy - 1.00 * scale]
        pts[13] = [ox + 0.28 * scale, oy - 0.94 * scale]
        pts[17] = [ox + 0.56 * scale, oy - 0.82 * scale]
        set_finger_up(5, dx=-0.06)
        set_finger_curled_up(9)
        set_finger_curled_up(13)
        set_finger_up(17, dx=0.06)
        # Thumb tucked over middle/ring PIP
        pts[1] = [ox - 0.24 * scale, oy - 0.30 * scale]
        pts[2] = [ox - 0.20 * scale, oy - 0.55 * scale]
        pts[3] = [ox - 0.05 * scale, oy - 0.70 * scale]
        pts[4] = [ox + 0.10 * scale, oy - 0.72 * scale]

    elif kind == "MIRROR_HAND":
        # Upright OK-pinch: thumb tip touches index tip, middle/ring/pinky extended up
        s = hand_side
        pts[0] = [ox, oy]
        pts[5] = [ox - s * 0.32 * scale, oy - 0.90 * scale]
        pts[9] = [ox, oy - 1.00 * scale]
        pts[13] = [ox + s * 0.28 * scale, oy - 0.92 * scale]
        pts[17] = [ox + s * 0.54 * scale, oy - 0.80 * scale]
        # Index curls into pinch ring
        pinch_x, pinch_y = ox - s * 0.35 * scale, oy - 1.35 * scale
        pts[6] = [ox - s * 0.35 * scale, oy - 1.18 * scale]
        pts[7] = [ox - s * 0.38 * scale, oy - 1.30 * scale]
        pts[8] = [pinch_x, pinch_y]
        pts[1] = [ox - s * 0.26 * scale, oy - 0.30 * scale]
        pts[2] = [ox - s * 0.38 * scale, oy - 0.68 * scale]
        pts[3] = [ox - s * 0.38 * scale, oy - 1.05 * scale]
        pts[4] = [pinch_x + s * 0.03 * scale, pinch_y + 0.02 * scale]
        set_finger_up(9, dx=-s * 0.04)
        set_finger_up(13, dx=s * 0.10)
        set_finger_up(17, dx=s * 0.25)

    elif kind == "SLING_RING":
        # Horizontal 2-finger point (index + middle extended together), ring/pinky curled, thumb tucked
        pts[0] = [ox, oy]
        pts[5] = [ox + 0.92 * scale, oy - 0.34 * scale]
        pts[9] = [ox + 1.00 * scale, oy]
        pts[13] = [ox + 0.92 * scale, oy + 0.28 * scale]
        pts[17] = [ox + 0.78 * scale, oy + 0.54 * scale]
        set_finger_right(5, dy=-0.02)
        set_finger_right(9, dy=0.02)
        set_finger_curled_right(13)
        set_finger_curled_right(17)
        # Thumb tucked inward under palm
        pts[1] = [ox + 0.30 * scale, oy - 0.22 * scale]
        pts[2] = [ox + 0.55 * scale, oy - 0.20 * scale]
        pts[3] = [ox + 0.72 * scale, oy - 0.08 * scale]
        pts[4] = [ox + 0.80 * scale, oy + 0.08 * scale]

    elif kind == "ASTRAL_PROJECTION":
        # Horizontal 2-finger point (index + middle extended), ring/pinky curled, thumb extended up
        pts[0] = [ox, oy]
        pts[5] = [ox + 0.92 * scale, oy - 0.34 * scale]
        pts[9] = [ox + 1.00 * scale, oy]
        pts[13] = [ox + 0.92 * scale, oy + 0.28 * scale]
        pts[17] = [ox + 0.78 * scale, oy + 0.54 * scale]
        set_finger_right(5, dy=-0.02)
        set_finger_right(9, dy=0.02)
        set_finger_curled_right(13)
        set_finger_curled_right(17)
        # Thumb extended strongly upward/outward
        pts[1] = [ox + 0.28 * scale, oy - 0.32 * scale]
        pts[2] = [ox + 0.48 * scale, oy - 0.62 * scale]
        pts[3] = [ox + 0.66 * scale, oy - 0.90 * scale]
        pts[4] = [ox + 0.82 * scale, oy - 1.18 * scale]

    elif kind == "ELDRITCH_SHIELD":
        # Open 5-finger spread palm
        pts[0] = [ox, oy]
        pts[5] = [ox - 0.36 * scale, oy - 0.90 * scale]
        pts[9] = [ox, oy - 1.00 * scale]
        pts[13] = [ox + 0.30 * scale, oy - 0.92 * scale]
        pts[17] = [ox + 0.58 * scale, oy - 0.78 * scale]
        set_finger_up(5, dx=-0.22)
        set_finger_up(9, dx=0.0)
        set_finger_up(13, dx=0.18)
        set_finger_up(17, dx=0.35)
        pts[1] = [ox - 0.32 * scale, oy - 0.25 * scale]
        pts[2] = [ox - 0.56 * scale, oy - 0.50 * scale]
        pts[3] = [ox - 0.78 * scale, oy - 0.72 * scale]
        pts[4] = [ox - 1.00 * scale, oy - 0.92 * scale]

    elif kind == "MYSTICAL_CHANNELING":
        # Tilted diagonally up-right: index + pinky extended wide, ring curled, thumb-middle mudra ring
        pts[0] = [ox, oy]
        # Axis tilted ~55 deg from vertical
        pts[5] = [ox + 0.72 * scale, oy - 0.68 * scale]
        pts[9] = [ox + 0.82 * scale, oy - 0.57 * scale]  # palm_size ~ 1.0
        pts[13] = [ox + 0.86 * scale, oy - 0.34 * scale]
        pts[17] = [ox + 0.84 * scale, oy - 0.12 * scale]
        # Index pointing diagonally up-right
        pts[6] = [ox + 1.02 * scale, oy - 0.88 * scale]
        pts[7] = [ox + 1.28 * scale, oy - 1.05 * scale]
        pts[8] = [ox + 1.54 * scale, oy - 1.22 * scale]
        # Pinky extended outward/down-right (wide splay from index)
        pts[18] = [ox + 1.10 * scale, oy + 0.04 * scale]
        pts[19] = [ox + 1.32 * scale, oy + 0.18 * scale]
        pts[20] = [ox + 1.52 * scale, oy + 0.32 * scale]
        # Middle bends forward toward thumb to form mudra contact
        pts[10] = [ox + 1.02 * scale, oy - 0.55 * scale]
        pts[11] = [ox + 1.04 * scale, oy - 0.36 * scale]
        pts[12] = [ox + 0.95 * scale, oy - 0.22 * scale]
        # Ring curled inward
        pts[14] = [ox + 0.94 * scale, oy - 0.22 * scale]
        pts[15] = [ox + 0.78 * scale, oy - 0.15 * scale]
        pts[16] = [ox + 0.64 * scale, oy - 0.12 * scale]
        # Thumb reaches forward to touch middle tip
        pts[1] = [ox + 0.35 * scale, oy - 0.35 * scale]
        pts[2] = [ox + 0.62 * scale, oy - 0.32 * scale]
        pts[3] = [ox + 0.82 * scale, oy - 0.26 * scale]
        pts[4] = [ox + 0.94 * scale, oy - 0.21 * scale]

    elif kind == "FIST":
        pts[0] = [ox, oy]
        pts[5] = [ox - 0.35 * scale, oy - 0.90 * scale]
        pts[9] = [ox, oy - 1.00 * scale]
        pts[13] = [ox + 0.30 * scale, oy - 0.92 * scale]
        pts[17] = [ox + 0.58 * scale, oy - 0.78 * scale]
        for b in (5, 9, 13, 17):
            set_finger_curled_up(b)
        pts[1] = [ox - 0.22 * scale, oy - 0.25 * scale]
        pts[2] = [ox - 0.25 * scale, oy - 0.50 * scale]
        pts[3] = [ox - 0.05 * scale, oy - 0.62 * scale]
        pts[4] = [ox + 0.15 * scale, oy - 0.65 * scale]

    elif kind == "INCORRECT_THREE_FINGERS":
        # Index + middle + ring up, pinky curled -> none of the 6 spells
        pts[0] = [ox, oy]
        pts[5] = [ox - 0.34 * scale, oy - 0.90 * scale]
        pts[9] = [ox, oy - 1.00 * scale]
        pts[13] = [ox + 0.28 * scale, oy - 0.92 * scale]
        pts[17] = [ox + 0.54 * scale, oy - 0.80 * scale]
        set_finger_up(5)
        set_finger_up(9)
        set_finger_up(13)
        set_finger_curled_up(17)
        pts[1] = [ox - 0.22 * scale, oy - 0.30 * scale]
        pts[2] = [ox - 0.22 * scale, oy - 0.55 * scale]
        pts[3] = [ox - 0.05 * scale, oy - 0.66 * scale]
        pts[4] = [ox + 0.10 * scale, oy - 0.68 * scale]

    else:
        raise ValueError(f"Unknown pose kind: {kind}")

    return pts


def wrap_hand(pts: np.ndarray, hand_id: int = 0) -> HandDetection:
    return HandDetection(
        hand_id=hand_id,
        keypoints=pts,
        raw_keypoints=pts,
        confidence=0.95,
        palm_center=compute_palm_center(pts),
        palm_size=compute_palm_size(pts),
    )


class TestMysticPoseClassifier(unittest.TestCase):
    def setUp(self) -> None:
        self.clf = MysticPoseClassifier()

    def test_all_six_gestures_and_scale_invariance(self) -> None:
        for scale in (55.0, 100.0, 165.0):
            ward, _ = self.clf.classify_frame([wrap_hand(make_mystic_pose("WARD_SEAL", scale=scale))])
            self.assertEqual(ward.spell, MysticSpell.WARD_SEAL)
            self.assertGreaterEqual(ward.confidence, 0.60)

            sling, _ = self.clf.classify_frame([wrap_hand(make_mystic_pose("SLING_RING", scale=scale))])
            self.assertEqual(sling.spell, MysticSpell.SLING_RING)
            self.assertGreaterEqual(sling.confidence, 0.60)

            astral, _ = self.clf.classify_frame([wrap_hand(make_mystic_pose("ASTRAL_PROJECTION", scale=scale))])
            self.assertEqual(astral.spell, MysticSpell.ASTRAL_PROJECTION)
            self.assertGreaterEqual(astral.confidence, 0.60)

            shield, _ = self.clf.classify_frame([wrap_hand(make_mystic_pose("ELDRITCH_SHIELD", scale=scale))])
            self.assertEqual(shield.spell, MysticSpell.ELDRITCH_SHIELD)
            self.assertGreaterEqual(shield.confidence, 0.65)

            channel, _ = self.clf.classify_frame([wrap_hand(make_mystic_pose("MYSTICAL_CHANNELING", scale=scale))])
            self.assertEqual(channel.scores[MysticSpell.MYSTICAL_CHANNELING], 0.0)
            self.assertNotEqual(channel.spell, MysticSpell.MYSTICAL_CHANNELING)

        opt_in_clf = MysticPoseClassifier(exclude_mystical_channeling=False)
        for scale in (55.0, 100.0, 165.0):
            channel, _ = opt_in_clf.classify_frame([wrap_hand(make_mystic_pose("MYSTICAL_CHANNELING", scale=scale))])
            self.assertEqual(channel.spell, MysticSpell.MYSTICAL_CHANNELING)
            self.assertGreaterEqual(channel.confidence, 0.60)

    def test_ward_seal_vs_mystical_channeling_separation(self) -> None:
        opt_in_clf = MysticPoseClassifier(exclude_mystical_channeling=False)
        ward, _ = opt_in_clf.classify_frame([wrap_hand(make_mystic_pose("WARD_SEAL"))])
        channel, _ = opt_in_clf.classify_frame([wrap_hand(make_mystic_pose("MYSTICAL_CHANNELING"))])

        self.assertEqual(ward.spell, MysticSpell.WARD_SEAL)
        self.assertGreater(
            ward.scores[MysticSpell.WARD_SEAL],
            ward.scores[MysticSpell.MYSTICAL_CHANNELING] + 0.25,
        )

        self.assertEqual(channel.spell, MysticSpell.MYSTICAL_CHANNELING)
        self.assertGreater(
            channel.scores[MysticSpell.MYSTICAL_CHANNELING],
            channel.scores[MysticSpell.WARD_SEAL] + 0.25,
        )

    def test_sling_ring_vs_astral_projection_separation(self) -> None:
        sling, _ = self.clf.classify_frame([wrap_hand(make_mystic_pose("SLING_RING"))])
        astral, _ = self.clf.classify_frame([wrap_hand(make_mystic_pose("ASTRAL_PROJECTION"))])

        self.assertEqual(sling.spell, MysticSpell.SLING_RING)
        self.assertGreater(
            sling.scores[MysticSpell.SLING_RING],
            sling.scores[MysticSpell.ASTRAL_PROJECTION] + 0.25,
        )

        self.assertEqual(astral.spell, MysticSpell.ASTRAL_PROJECTION)
        self.assertGreater(
            astral.scores[MysticSpell.ASTRAL_PROJECTION],
            astral.scores[MysticSpell.SLING_RING] + 0.25,
        )

    def test_mirror_dimension_requires_two_hands(self) -> None:
        left = wrap_hand(make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(290.0, 320.0), hand_side=1.0), hand_id=0)
        right = wrap_hand(make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(340.0, 320.0), hand_side=-1.0), hand_id=1)

        single, _ = self.clf.classify_frame([left])
        self.assertNotEqual(single.spell, MysticSpell.MIRROR_DIMENSION)
        self.assertEqual(single.scores[MysticSpell.MIRROR_DIMENSION], 0.0)

        dual, _ = self.clf.classify_frame([left, right])
        self.assertEqual(dual.spell, MysticSpell.MIRROR_DIMENSION)
        self.assertGreaterEqual(dual.confidence, 0.65)

    def test_rejects_incorrect_and_fist_poses(self) -> None:
        incorrect, _ = self.clf.classify_frame([wrap_hand(make_mystic_pose("INCORRECT_THREE_FINGERS"))])
        self.assertEqual(incorrect.spell, MysticSpell.NONE)

        fist, _ = self.clf.classify_frame([wrap_hand(make_mystic_pose("FIST"))])
        self.assertEqual(fist.spell, MysticSpell.FIST)

    def test_recognizer_debounce_conflict_prevention_and_sling_ring_circle(self) -> None:
        rec = GestureRecognizer(debounce_frames=3)
        fx = EffectsManager()
        t = 1.0

        # 1. Single glitch frame of WARD_SEAL must NOT trigger spell yet
        states, evs = rec.update([wrap_hand(make_mystic_pose("WARD_SEAL"))], timestamp=t)
        self.assertEqual(rec.active_spell, MysticSpell.NONE)

        # 3 frames confirms WARD_SEAL and activates WardBarrier only
        for _ in range(3):
            t += 0.04
            states, evs = rec.update([wrap_hand(make_mystic_pose("WARD_SEAL"))], timestamp=t)
            fx.update(0.04, states, evs)
        self.assertEqual(rec.active_spell, MysticSpell.WARD_SEAL)
        self.assertTrue(fx._hand_effects[0].ward.fade.active)
        self.assertFalse(fx._hand_effects[0].shield.fade.active)

        # 2. Switching to ASTRAL_PROJECTION deactivates WardBarrier (no conflicting spells)
        for _ in range(4):
            t += 0.04
            states, evs = rec.update([wrap_hand(make_mystic_pose("ASTRAL_PROJECTION"))], timestamp=t)
            fx.update(0.04, states, evs)
        self.assertEqual(rec.active_spell, MysticSpell.ASTRAL_PROJECTION)
        self.assertTrue(fx._hand_effects[0].astral.fade.active)
        self.assertFalse(fx._hand_effects[0].ward.fade.active)

        # 3. Switching to MIRROR_DIMENSION (2 hands) suppresses single-hand spells
        left = wrap_hand(make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(280.0, 320.0), hand_side=1.0), hand_id=0)
        right = wrap_hand(make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(350.0, 320.0), hand_side=-1.0), hand_id=1)
        for _ in range(3):
            t += 0.04
            states, evs = rec.update([left, right], timestamp=t)
            fx.update(0.04, states, evs)
        self.assertEqual(rec.active_spell, MysticSpell.MIRROR_DIMENSION)
        self.assertTrue(fx.mirror_dimension.fade.active)
        self.assertFalse(fx._hand_effects[0].astral.fade.active)

        # 4. Drawing a circle with SLING_RING activates MysticPortal via preserved CircleDetector
        rec.reset()
        portal_events = []
        for i in range(16):
            t += 0.06
            theta = (i / 15.0) * (2.0 * np.pi)
            hx = 260.0 + 95.0 * np.cos(theta)
            hy = 240.0 + 80.0 * np.sin(theta)
            pose = make_mystic_pose("SLING_RING", scale=85.0, offset=(hx, hy))
            states, evs = rec.update([wrap_hand(pose, hand_id=0)], timestamp=t)
            fx.update(0.06, states, evs)
            portal_events.extend(e for e in evs if e.event_type == GestureEventType.CIRCLE_COMPLETE)

        self.assertEqual(len(portal_events), 1)
        self.assertTrue(fx.has_active_portal())


if __name__ == "__main__":
    unittest.main()
