"""Phase 1 end-to-end regression & 5-seal robustness tests."""

from __future__ import annotations

import math
import unittest

import numpy as np

from effects import EffectsManager
from gestures import GestureEventType, GestureRecognizer
from pose_classifier import CalibratedPoseModel, MysticPoseClassifier, MysticSpell, extract_frame_feature_vector
from tests.test_gestures import make_pose, wrap_detection
from tests.test_pose_classifier import make_mystic_pose, wrap_hand


def _rotate_pose(pts: np.ndarray, deg: float) -> np.ndarray:
    center = pts[0]
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    diff = pts - center
    rot = np.column_stack([diff[:, 0] * ca - diff[:, 1] * sa, diff[:, 0] * sa + diff[:, 1] * ca])
    return (center + rot).astype(np.float32)


class TestPhase1Regression(unittest.TestCase):
    def test_circle_portal_across_15_and_30_fps_and_no_lasting_string(self) -> None:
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

                    self.assertTrue(circle_fired)
                    self.assertTrue(fx.has_active_portal())
                    # No lasting string remains active once portal opens
                    self.assertFalse(fx._hand_effects[0].energy_string.fade.active)

    def test_straight_point_drag_string_then_circle_portal_same_hand(self) -> None:
        rec = GestureRecognizer(debounce_frames=3)
        fx = EffectsManager()
        t = 1.0

        # 1. Straight POINT drag -> string appears, follows, no portal
        for i in range(12):
            t += 0.04
            det = wrap_detection(make_pose("POINT", scale=90.0, offset=(160.0 + i * 18.0, 240.0)), hand_id=0)
            states, evs = rec.update([det], timestamp=t)
            fx.update(0.04, states, evs)
        self.assertTrue(fx._hand_effects[0].energy_string.fade.active)
        self.assertFalse(fx.has_active_portal())

        # 2. Stop pointing -> string disappears cleanly
        none_det = wrap_detection(make_pose("FIST", scale=90.0, offset=(360.0, 240.0)), hand_id=0)
        for _ in range(16):
            t += 0.04
            states, evs = rec.update([none_det], timestamp=t)
            fx.update(0.04, states, evs)
        self.assertFalse(fx._hand_effects[0].energy_string.is_visible)

        # 3. Same hand draws a circle -> portal opens
        cx, cy, radius = 320.0, 240.0, 110.0
        circle_fired = False
        for i in range(42):
            t += 1.0 / 30.0
            theta = (i / 40.0) * math.tau
            det = wrap_detection(
                make_pose("POINT", scale=90.0, offset=(cx + radius * math.cos(theta), cy + radius * math.sin(theta))),
                hand_id=0,
            )
            states, evs = rec.update([det], timestamp=t)
            fx.update(1.0 / 30.0, states, evs)
            if any(ev.event_type == GestureEventType.CIRCLE_COMPLETE for ev in evs):
                circle_fired = True

        self.assertTrue(circle_fired)
        self.assertTrue(fx.has_active_portal())

    def test_all_five_seals_trigger_and_clean_up_after_ending(self) -> None:
        cases = (
            ("WARD_SEAL", MysticSpell.WARD_SEAL, lambda fx: fx._hand_effects[0].ward.fade.active),
            ("SLING_RING", MysticSpell.SLING_RING, lambda fx: True),
            ("ASTRAL_PROJECTION", MysticSpell.ASTRAL_PROJECTION, lambda fx: fx._hand_effects[0].astral.fade.active),
            ("ELDRITCH_SHIELD", MysticSpell.ELDRITCH_SHIELD, lambda fx: fx._hand_effects[0].shield.fade.active),
        )
        for pose_name, expected_spell, fx_check in cases:
            with self.subTest(seal=pose_name):
                rec = GestureRecognizer(debounce_frames=3)
                fx = EffectsManager()
                t = 1.0
                hand = wrap_hand(make_mystic_pose(pose_name, scale=90.0), hand_id=0)
                for _ in range(6):
                    t += 0.04
                    states, evs = rec.update([hand], timestamp=t)
                    fx.update(0.04, states, evs)
                self.assertEqual(rec.active_spell, expected_spell)
                self.assertTrue(fx_check(fx))

                # End with FIST and let fade finish
                fist = wrap_hand(make_mystic_pose("FIST", scale=90.0), hand_id=0)
                t += 0.04
                states, evs = rec.update([fist], timestamp=t)
                fx.update(0.04, states, evs)
                for _ in range(25):
                    t += 0.05
                    states, evs = rec.update([], timestamp=t)
                    fx.update(0.05, states, evs)
                self.assertEqual(len(fx._hand_effects), 0)

        # Mirror Dimension (2 hands)
        rec = GestureRecognizer(debounce_frames=3)
        fx = EffectsManager()
        t = 1.0
        left = wrap_hand(make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(280.0, 310.0), hand_side=1.0), hand_id=0)
        right = wrap_hand(make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(360.0, 310.0), hand_side=-1.0), hand_id=1)
        for _ in range(6):
            t += 0.04
            states, evs = rec.update([left, right], timestamp=t)
            fx.update(0.04, states, evs)
        self.assertEqual(rec.active_spell, MysticSpell.MIRROR_DIMENSION)
        self.assertTrue(fx.mirror_dimension.fade.active)

        for _ in range(25):
            t += 0.05
            states, evs = rec.update([], timestamp=t)
            fx.update(0.05, states, evs)
        self.assertFalse(fx.mirror_dimension.is_visible)

    def test_five_seal_robustness_under_noise_and_rotation(self) -> None:
        rng = np.random.default_rng(42)
        clf = MysticPoseClassifier()
        scale = 90.0
        n_trials = 60

        for pose_name, expected_spell in (
            ("WARD_SEAL", MysticSpell.WARD_SEAL),
            ("SLING_RING", MysticSpell.SLING_RING),
            ("ASTRAL_PROJECTION", MysticSpell.ASTRAL_PROJECTION),
            ("ELDRITCH_SHIELD", MysticSpell.ELDRITCH_SHIELD),
        ):
            correct = 0
            for _ in range(n_trials):
                p = _rotate_pose(make_mystic_pose(pose_name, scale=scale), float(rng.uniform(-25.0, 25.0)))
                p += rng.normal(0.0, 0.03 * scale, size=p.shape).astype(np.float32)
                res, _ = clf.classify_frame([wrap_hand(p)])
                self.assertIn(res.spell, (expected_spell, MysticSpell.NONE))
                if res.spell == expected_spell:
                    correct += 1
            self.assertGreaterEqual(correct / n_trials, 0.90, f"{pose_name} accuracy {correct}/{n_trials} < 90%")

        mirror_ok = 0
        for _ in range(n_trials):
            deg = float(rng.uniform(-25.0, 25.0))
            p0 = _rotate_pose(make_mystic_pose("MIRROR_HAND", scale=scale, offset=(280.0, 310.0), hand_side=1.0), deg)
            p1 = _rotate_pose(make_mystic_pose("MIRROR_HAND", scale=scale, offset=(360.0, 310.0), hand_side=-1.0), deg)
            p0 += rng.normal(0.0, 0.03 * scale, size=p0.shape).astype(np.float32)
            p1 += rng.normal(0.0, 0.03 * scale, size=p1.shape).astype(np.float32)
            res, _ = clf.classify_frame([wrap_hand(p0, 0), wrap_hand(p1, 1)])
            self.assertIn(res.spell, (MysticSpell.MIRROR_DIMENSION, MysticSpell.NONE))
            if res.spell == MysticSpell.MIRROR_DIMENSION:
                mirror_ok += 1
        self.assertGreaterEqual(mirror_ok / n_trials, 0.90)

    def test_low_confidence_calibrated_model_falls_back_to_heuristic(self) -> None:
        # Build a calibrated model that outputs near-uniform low probabilities
        ward = wrap_hand(make_mystic_pose("WARD_SEAL", scale=90.0))
        feat_dim = len(extract_frame_feature_vector([ward]))
        labels = [
            MysticSpell.NONE.value,
            MysticSpell.WARD_SEAL.value,
            MysticSpell.MIRROR_DIMENSION.value,
            MysticSpell.SLING_RING.value,
            MysticSpell.ASTRAL_PROJECTION.value,
            MysticSpell.ELDRITCH_SHIELD.value,
            MysticSpell.MYSTICAL_CHANNELING.value,
        ]
        cal = CalibratedPoseModel(
            mean=np.zeros(feat_dim, dtype=np.float32),
            std=np.ones(feat_dim, dtype=np.float32),
            w1=np.zeros((feat_dim, 4), dtype=np.float32),
            b1=np.zeros(4, dtype=np.float32),
            w2=np.zeros((4, len(labels)), dtype=np.float32),
            b2=np.zeros(len(labels), dtype=np.float32),
            labels=labels,
        )
        clf = MysticPoseClassifier(calibrated_model=cal, calibrated_confidence_threshold=0.65)
        res, _ = clf.classify_frame([ward])
        self.assertEqual(res.spell, MysticSpell.WARD_SEAL)


if __name__ == "__main__":
    unittest.main()
