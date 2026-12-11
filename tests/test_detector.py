"""Unit tests for detector.py geometry, EMA smoothing, multi-hand tracking, and missing detections."""

from __future__ import annotations

import unittest
from typing import Optional

import numpy as np

from detector import (
    PALM_KEYPOINT_INDICES,
    HandDetector,
    apply_ema,
    compute_palm_center,
    compute_palm_size,
)


def make_hand_keypoints(cx: float = 300.0, cy: float = 300.0, scale: float = 100.0) -> np.ndarray:
    """Create a deterministic 21-keypoint hand pose centered roughly around (cx, cy)."""
    pts = np.zeros((21, 2), dtype=np.float32)
    pts[0] = [cx, cy + scale * 0.5]  # wrist
    # Knuckles (5, 9, 13, 17)
    pts[5] = [cx - scale * 0.3, cy - scale * 0.2]
    pts[9] = [cx - scale * 0.05, cy - scale * 0.3]
    pts[13] = [cx + scale * 0.2, cy - scale * 0.2]
    pts[17] = [cx + scale * 0.4, cy - scale * 0.1]
    # Thumb (1..4)
    pts[1] = [cx - scale * 0.2, cy + scale * 0.3]
    pts[2] = [cx - scale * 0.35, cy + scale * 0.1]
    pts[3] = [cx - scale * 0.45, cy - scale * 0.05]
    pts[4] = [cx - scale * 0.55, cy - scale * 0.2]
    # Index, Middle, Ring, Pinky phalanges
    for base, tip_x in ((5, -0.35), (9, -0.05), (13, 0.22), (17, 0.45)):
        bx, by = pts[base]
        pts[base + 1] = [bx + tip_x * scale * 0.05, by - scale * 0.2]
        pts[base + 2] = [bx + tip_x * scale * 0.08, by - scale * 0.4]
        pts[base + 3] = [bx + tip_x * scale * 0.10, by - scale * 0.6]
    return pts


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def __len__(self) -> int:
        return len(self._arr)


class _FakeKeypoints:
    def __init__(self, xy: np.ndarray) -> None:
        self.xy = _FakeTensor(xy)


class _FakeBoxes:
    def __init__(self, conf: np.ndarray, xyxy: np.ndarray) -> None:
        self.conf = _FakeTensor(conf)
        self.xyxy = _FakeTensor(xyxy)


class _FakeResult:
    def __init__(self, xy: Optional[np.ndarray], conf: Optional[np.ndarray] = None, xyxy: Optional[np.ndarray] = None) -> None:
        self.keypoints = _FakeKeypoints(xy) if xy is not None else None
        self.boxes = _FakeBoxes(conf, xyxy) if conf is not None and xyxy is not None else None


class _FakeModel:
    def __init__(self) -> None:
        self.next_results = []
        self.predict_calls = 0
        self.last_kwargs = {}

    def predict(self, frame: np.ndarray, **kwargs):
        self.predict_calls += 1
        self.last_kwargs = dict(kwargs)
        return self.next_results


class TestDetector(unittest.TestCase):
    def test_missing_weights_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            HandDetector(model_path="non_existent_best_weights.pt")

    def test_palm_center_and_size(self) -> None:
        pts = make_hand_keypoints(cx=200.0, cy=250.0, scale=100.0)
        expected_center = pts[list(PALM_KEYPOINT_INDICES)].mean(axis=0)
        cx, cy = compute_palm_center(pts)
        self.assertAlmostEqual(cx, float(expected_center[0]), places=4)
        self.assertAlmostEqual(cy, float(expected_center[1]), places=4)

        expected_size = float(np.linalg.norm(pts[9] - pts[0]))
        self.assertAlmostEqual(compute_palm_size(pts), expected_size, places=4)

    def test_ema_smoothing(self) -> None:
        p1 = make_hand_keypoints(cx=100.0, cy=100.0)
        p2 = make_hand_keypoints(cx=120.0, cy=100.0)
        first = apply_ema(None, p1, alpha=0.5)
        np.testing.assert_allclose(first, p1)
        second = apply_ema(first, p2, alpha=0.5)
        np.testing.assert_allclose(second, 0.5 * p2 + 0.5 * p1, atol=1e-4)

    def test_multi_hand_tracking_and_missing_detections(self) -> None:
        fake_model = _FakeModel()
        detector = HandDetector(_model=fake_model, ema_alpha=0.5, max_missed_frames=2)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        hand_left = make_hand_keypoints(cx=150.0, cy=240.0, scale=80.0)
        hand_right = make_hand_keypoints(cx=480.0, cy=240.0, scale=80.0)

        # Frame 1: two hands detected
        fake_model.next_results = [
            _FakeResult(
                xy=np.stack([hand_left, hand_right]),
                conf=np.array([0.91, 0.88], dtype=np.float32),
                xyxy=np.array([[100, 150, 200, 300], [430, 150, 530, 300]], dtype=np.float32),
            )
        ]
        dets1 = detector.detect(frame)
        self.assertEqual(len(dets1), 2)
        self.assertEqual(dets1[0].keypoints.shape, (21, 2))
        self.assertEqual(dets1[1].keypoints.shape, (21, 2))
        id_left, id_right = dets1[0].hand_id, dets1[1].hand_id
        self.assertNotEqual(id_left, id_right)

        # Frame 2: missing detections -> returns empty list without crashing
        fake_model.next_results = [_FakeResult(xy=np.zeros((0, 21, 2), dtype=np.float32))]
        dets_empty = detector.detect(frame)
        self.assertEqual(dets_empty, [])

        # Frame 3: hands return in swapped order -> IDs remain consistent & EMA resumes
        fake_model.next_results = [
            _FakeResult(
                xy=np.stack([hand_right + 10.0, hand_left + 10.0]),
                conf=np.array([0.90, 0.89], dtype=np.float32),
                xyxy=np.array([[440, 160, 540, 310], [110, 160, 210, 310]], dtype=np.float32),
            )
        ]
        dets3 = detector.detect(frame)
        self.assertEqual(len(dets3), 2)
        self.assertEqual(dets3[0].hand_id, id_right)
        self.assertEqual(dets3[1].hand_id, id_left)
        # One Euro Filter smooths the +10.0 step (between 0 and +10.0, not raw +10.0)
        delta = dets3[0].keypoints - hand_right
        self.assertTrue(np.all(delta > 0.5))
        self.assertTrue(np.all(delta < 9.5))

        # Empty/None frame handled safely
        self.assertEqual(detector.detect(None), [])
        self.assertEqual(detector.detect(np.array([], dtype=np.uint8)), [])

    def test_explicit_imgsz_416_passed_to_predict(self) -> None:
        fake_model = _FakeModel()
        detector = HandDetector(_model=fake_model)
        self.assertEqual(detector.imgsz, 416)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detector.detect(frame)
        self.assertEqual(fake_model.last_kwargs.get("imgsz"), 416)


if __name__ == "__main__":
    unittest.main()
