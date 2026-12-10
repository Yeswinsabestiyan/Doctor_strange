"""Unit tests for diagnostic keypoint confidences and calibration/validation workflow."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from calibrate_gestures import (
    evaluate_validation_samples,
    format_validation_report,
    save_samples,
    serialize_sample,
    train_from_samples,
)
from detector import HandDetector
from pose_classifier import CalibratedPoseModel, MysticPoseClassifier, MysticSpell
from test_model import draw_hand_annotations
from tests.test_detector import _FakeKeypoints, _FakeModel, _FakeTensor
from tests.test_pose_classifier import make_mystic_pose, wrap_hand


class _FakeKeypointsWithConf(_FakeKeypoints):
    def __init__(self, xy: np.ndarray, conf: np.ndarray) -> None:
        super().__init__(xy)
        self.conf = _FakeTensor(conf)


class _FakeResultWithConf:
    def __init__(self, xy: np.ndarray, kpt_conf: np.ndarray) -> None:
        self.keypoints = _FakeKeypointsWithConf(xy, kpt_conf)
        self.boxes = None


class TestCalibrationAndDiagnostics(unittest.TestCase):
    def test_detector_extracts_keypoint_confs_and_draws_diagnostics(self) -> None:
        fake_model = _FakeModel()
        detector = HandDetector(_model=fake_model, ema_alpha=1.0)
        pose = make_mystic_pose("WARD_SEAL", scale=90.0)
        kpt_conf = np.linspace(0.35, 0.98, 21, dtype=np.float32)
        fake_model.next_results = [_FakeResultWithConf(np.expand_dims(pose, 0), np.expand_dims(kpt_conf, 0))]

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = detector.detect(frame)
        self.assertEqual(len(dets), 1)
        self.assertIsNotNone(dets[0].keypoint_confs)
        np.testing.assert_allclose(dets[0].keypoint_confs, kpt_conf, atol=1e-5)

        out = draw_hand_annotations(
            frame,
            dets[0].keypoints,
            box_conf=0.9,
            keypoint_confs=dets[0].keypoint_confs,
            show_kpt_details=True,
        )
        self.assertGreater(int(out.sum()), 0)

    def _build_noisy_samples(self, seed: int, count_per_class: int) -> list[dict]:
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        samples = []
        t = 10.0

        mapping = (
            (MysticSpell.WARD_SEAL, "WARD_SEAL"),
            (MysticSpell.SLING_RING, "SLING_RING"),
            (MysticSpell.ASTRAL_PROJECTION, "ASTRAL_PROJECTION"),
            (MysticSpell.ELDRITCH_SHIELD, "ELDRITCH_SHIELD"),
            (MysticSpell.MYSTICAL_CHANNELING, "MYSTICAL_CHANNELING"),
            (MysticSpell.NONE, "INCORRECT_THREE_FINGERS"),
        )

        for spell, pose_name in mapping:
            for _ in range(count_per_class):
                t += 0.05
                scale = rng.uniform(70.0, 125.0)
                pose = make_mystic_pose(pose_name, scale=scale)
                pose += np_rng.normal(0.0, 2.0, size=pose.shape).astype(np.float32)
                samples.append(serialize_sample(spell, [wrap_hand(pose)], t))

        for _ in range(count_per_class):
            t += 0.05
            scale = rng.uniform(75.0, 115.0)
            p0 = make_mystic_pose("MIRROR_HAND", scale=scale, offset=(290.0, 320.0), hand_side=1.0)
            p1 = make_mystic_pose("MIRROR_HAND", scale=scale, offset=(345.0, 320.0), hand_side=-1.0)
            p0 += np_rng.normal(0.0, 2.0, size=p0.shape).astype(np.float32)
            p1 += np_rng.normal(0.0, 2.0, size=p1.shape).astype(np.float32)
            samples.append(
                serialize_sample(
                    MysticSpell.MIRROR_DIMENSION,
                    [wrap_hand(p0, hand_id=0), wrap_hand(p1, hand_id=1)],
                    t,
                )
            )
        return samples

    def test_train_save_load_and_heldout_validation(self) -> None:
        train_samples = self._build_noisy_samples(seed=10, count_per_class=12)
        val_samples = self._build_noisy_samples(seed=99, count_per_class=8)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_path = tmp / "train.jsonl"
            model_path = tmp / "model.npz"
            save_samples(train_path, train_samples)

            model, summary = train_from_samples(train_path, model_path)
            self.assertTrue(model_path.is_file())
            self.assertGreaterEqual(summary["train_fit_accuracy"], 0.90)

            reloaded = CalibratedPoseModel.load(model_path)
            clf = MysticPoseClassifier(calibrated_model=reloaded, exclude_mystical_channeling=False)
            report = evaluate_validation_samples(val_samples, clf, debounce_frames=3)

            self.assertGreaterEqual(report.overall_accuracy, 0.90)
            self.assertLessEqual(report.false_detection_rate, 0.15)
            self.assertGreaterEqual(report.stability_pct, 80.0)
            text = format_validation_report(report)
            self.assertIn("Confusion Matrix", text)

            # Single-hand Mirror hand cannot trigger 2-hand MIRROR_DIMENSION
            single_mirror = wrap_hand(make_mystic_pose("MIRROR_HAND"))
            res, _ = clf.classify_frame([single_mirror])
            self.assertNotEqual(res.spell, MysticSpell.MIRROR_DIMENSION)


if __name__ == "__main__":
    unittest.main()
