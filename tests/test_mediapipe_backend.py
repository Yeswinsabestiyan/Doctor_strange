"""Unit tests for MediaPipeHandDetector, backend switching, and detector comparison."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from calibrate_gestures import deserialize_detections, serialize_sample
from compare_detectors import format_comparison, run_detector_on_manifest
from detector import create_detector
from mediapipe_detector import MediaPipeHandDetector
from pose_classifier import MysticSpell
from tests.test_pose_classifier import make_mystic_pose


@dataclass
class _FakeLandmark:
    x: float
    y: float
    z: float = 0.0
    visibility: Optional[float] = 0.95
    presence: Optional[float] = 0.97


@dataclass
class _FakeCategory:
    category_name: str
    score: float


@dataclass
class _FakeMPResult:
    hand_landmarks: list
    handedness: list


class _FakeLandmarker:
    def __init__(self) -> None:
        self.next_result = _FakeMPResult(hand_landmarks=[], handedness=[])
        self.calls = 0

    def detect(self, image) -> _FakeMPResult:
        self.calls += 1
        return self.next_result

    def detect_for_video(self, image, ts_ms: int) -> _FakeMPResult:
        self.calls += 1
        return self.next_result


def _pts_to_norm_lms(pts: np.ndarray, w: int = 640, h: int = 480) -> list[_FakeLandmark]:
    return [_FakeLandmark(x=float(x) / w, y=float(y) / h) for x, y in pts]


class TestMediaPipeBackend(unittest.TestCase):
    def test_mediapipe_two_hand_landmarks_handedness_ema_and_missing(self) -> None:
        fake_lm = _FakeLandmarker()
        det = MediaPipeHandDetector(_landmarker=fake_lm, ema_alpha=0.5)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        left_pts = make_mystic_pose("WARD_SEAL", scale=85.0, offset=(220.0, 300.0))
        right_pts = make_mystic_pose("ELDRITCH_SHIELD", scale=85.0, offset=(430.0, 300.0))

        fake_lm.next_result = _FakeMPResult(
            hand_landmarks=[_pts_to_norm_lms(left_pts), _pts_to_norm_lms(right_pts)],
            handedness=[[_FakeCategory("Left", 0.96)], [_FakeCategory("Right", 0.93)]],
        )
        res1 = det.detect(frame)
        self.assertEqual(len(res1), 2)
        self.assertEqual(res1[0].keypoints.shape, (21, 2))
        self.assertEqual(res1[0].handedness, "Left")
        self.assertAlmostEqual(res1[0].confidence, 0.96, places=4)
        self.assertEqual(res1[1].handedness, "Right")
        self.assertIsNotNone(res1[0].keypoint_confs)
        np.testing.assert_allclose(res1[0].keypoints, left_pts, atol=1e-3)

        # Missing detection handled cleanly
        fake_lm.next_result = _FakeMPResult(hand_landmarks=[], handedness=[])
        self.assertEqual(det.detect(frame), [])

        # Serialization preserves handedness
        payload = serialize_sample(MysticSpell.WARD_SEAL, res1, 1.0)
        restored = deserialize_detections(payload)
        self.assertEqual(restored[0].handedness, "Left")
        self.assertAlmostEqual(restored[1].handedness_score, 0.93, places=4)

    def test_create_detector_switches_backends(self) -> None:
        mp_det = create_detector("mediapipe")
        try:
            self.assertIsInstance(mp_det, MediaPipeHandDetector)
        finally:
            mp_det.close()

        yolo_det = create_detector("yolo", model_path="best.pt")
        self.assertEqual(yolo_det.imgsz, 416)

        with self.assertRaises(ValueError):
            create_detector("unknown_backend")

    def test_compare_detectors_on_saved_image_manifest(self) -> None:
        fake_lm_a = _FakeLandmarker()
        fake_lm_b = _FakeLandmarker()
        det_a = MediaPipeHandDetector(_landmarker=fake_lm_a, ema_alpha=1.0)
        det_b = MediaPipeHandDetector(_landmarker=fake_lm_b, ema_alpha=1.0)

        ward_pts = make_mystic_pose("WARD_SEAL", scale=90.0)
        fake_lm_a.next_result = _FakeMPResult(
            hand_landmarks=[_pts_to_norm_lms(ward_pts)],
            handedness=[[_FakeCategory("Right", 0.95)]],
        )
        fake_lm_b.next_result = _FakeMPResult(
            hand_landmarks=[_pts_to_norm_lms(ward_pts)],
            handedness=[[_FakeCategory("Right", 0.92)]],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "f0.jpg"
            cv2.imwrite(str(img_path), np.zeros((480, 640, 3), dtype=np.uint8))
            manifest = [
                {"image_path": str(img_path), "label": MysticSpell.WARD_SEAL.value, "timestamp": 0.1},
                {"image_path": str(img_path), "label": MysticSpell.WARD_SEAL.value, "timestamp": 0.2},
            ]
            _, m_a = run_detector_on_manifest(manifest, det_a, tmp)
            _, m_b = run_detector_on_manifest(manifest, det_b, tmp)
            text = format_comparison(m_a, m_b)
            self.assertIn("DETECTOR COMPARISON", text)
            self.assertGreater(m_a.ward_curl_gap, 0.3)

    def test_zero_presence_landmarks_not_dropped_and_visualizer_renders(self) -> None:
        from tracking_visualizer import TrackingVisualizer

        fake_lm = _FakeLandmarker()
        det = MediaPipeHandDetector(_landmarker=fake_lm, ema_alpha=1.0)
        pts = make_mystic_pose("ELDRITCH_SHIELD", scale=95.0)
        lms = _pts_to_norm_lms(pts)
        for lm in lms:
            lm.presence = 0.0
            lm.visibility = 0.0
        fake_lm.next_result = _FakeMPResult(
            hand_landmarks=[lms],
            handedness=[[_FakeCategory("Right", 0.91)]],
        )
        hands = det.detect(np.zeros((480, 640, 3), dtype=np.uint8), timestamp_ms=10)
        self.assertEqual(len(hands), 1)
        self.assertAlmostEqual(hands[0].confidence, 0.91, places=4)

        vis = TrackingVisualizer()
        out = vis.render(np.zeros((480, 640, 3), dtype=np.uint8), hands)
        self.assertEqual(out.shape, (480, 640, 3))
        self.assertGreater(int(out.sum()), 0)

        vis.show_legend = False
        out_no_legend = vis.render(np.zeros((480, 640, 3), dtype=np.uint8), [])
        self.assertEqual(out_no_legend.shape, (480, 640, 3))

    def test_mediapipe_timestamp_sec_video_mode_and_process_frame(self) -> None:
        from effects import EffectsManager
        from gestures import GestureRecognizer
        from main import process_frame

        fake_lm = _FakeLandmarker()
        det = MediaPipeHandDetector(_landmarker=fake_lm, running_mode="VIDEO", ema_alpha=1.0)
        pts = make_mystic_pose("WARD_SEAL", scale=90.0)
        fake_lm.next_result = _FakeMPResult(
            hand_landmarks=[_pts_to_norm_lms(pts)],
            handedness=[[_FakeCategory("Right", 0.94)]],
        )
        rec = GestureRecognizer(debounce_frames=3)
        fx = EffectsManager()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Regression: process_frame with timestamp_sec & timestamp_ms must not raise TypeError
        out, hands, states = process_frame(
            frame=frame,
            detector=det,
            recognizer=rec,
            effects=fx,
            dt=0.033,
            mirror=False,
            timestamp_sec=1.0,
            timestamp_ms=1000,
        )
        self.assertEqual(out.shape, (480, 640, 3))
        self.assertEqual(len(hands), 1)
        self.assertEqual(len(states), 1)

    def test_two_hand_crossing_and_mirror_dimension_midpoint(self) -> None:
        from effects import EffectsManager
        from gestures import GestureRecognizer

        fake_lm = _FakeLandmarker()
        det = MediaPipeHandDetector(_landmarker=fake_lm, ema_alpha=1.0)
        rec = GestureRecognizer(debounce_frames=3)
        fx = EffectsManager(dropout_grace_sec=0.20)

        t = 1.0
        # Cross two Mirror hands past each other while preserving Left/Right identity
        for step in range(6):
            t += 0.04
            lx = 250.0 + step * 25.0
            rx = 390.0 - step * 25.0
            left_pts = make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(lx, 310.0), hand_side=1.0)
            right_pts = make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(rx, 310.0), hand_side=-1.0)
            fake_lm.next_result = _FakeMPResult(
                hand_landmarks=[_pts_to_norm_lms(left_pts), _pts_to_norm_lms(right_pts)],
                handedness=[[_FakeCategory("Left", 0.95)], [_FakeCategory("Right", 0.95)]],
            )
            hands = det.detect(np.zeros((480, 640, 3), dtype=np.uint8), timestamp_sec=t)
            states, evs = rec.update(hands, timestamp=t)
            fx.update(0.04, states, evs)

        self.assertEqual(rec.active_spell, MysticSpell.MIRROR_DIMENSION)
        self.assertTrue(fx.mirror_dimension.fade.active)
        # One hand temporarily disappears -> stays active within 200ms dropout grace
        fake_lm.next_result = _FakeMPResult(
            hand_landmarks=[_pts_to_norm_lms(make_mystic_pose("MIRROR_HAND", scale=90.0, offset=(350.0, 310.0), hand_side=1.0))],
            handedness=[[_FakeCategory("Left", 0.95)]],
        )
        t += 0.04
        hands1 = det.detect(np.zeros((480, 640, 3), dtype=np.uint8), timestamp_sec=t)
        states1, evs1 = rec.update(hands1, timestamp=t)
        fx.update(0.04, states1, evs1)
        self.assertTrue(fx.mirror_dimension.fade.active)


if __name__ == "__main__":
    unittest.main()
