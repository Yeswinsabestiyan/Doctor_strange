"""Integration tests for main.py pipeline (mirroring, detection, gestures, effects, HUD)."""

from __future__ import annotations

import unittest

import numpy as np

from detector import HandDetector
from effects import EffectsManager
from gestures import GestureRecognizer, GestureType
from main import draw_hud, process_frame, run_app
from tests.test_detector import _FakeModel, _FakeResult
from tests.test_gestures import make_pose


class TestMainPipeline(unittest.TestCase):
    def test_run_app_fails_cleanly_without_weights(self) -> None:
        self.assertFalse(run_app(model_path="missing_best_weights.pt"))

    def test_end_to_end_pipeline_with_mirroring_and_effects(self) -> None:
        fake_model = _FakeModel()
        detector = HandDetector(_model=fake_model, ema_alpha=0.5)
        recognizer = GestureRecognizer(debounce_frames=3)
        effects = EffectsManager()

        # Left-side marker pixel to verify horizontal mirroring
        raw_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        raw_frame[10, 10] = (10, 20, 30)

        open_pose = make_pose("OPEN_PALM", scale=90.0, offset=(320.0, 320.0))
        fake_model.next_results = [
            _FakeResult(
                xy=np.expand_dims(open_pose, axis=0),
                conf=np.array([0.95], dtype=np.float32),
                xyxy=np.array([[220, 150, 420, 360]], dtype=np.float32),
            )
        ]

        # Run 4 frames to pass 3-frame debounce and activate MandalaShield
        for _ in range(4):
            out, dets, states = process_frame(
                raw_frame,
                detector=detector,
                recognizer=recognizer,
                effects=effects,
                dt=0.03,
                mirror=True,
                show_debug=True,
            )

        self.assertEqual(len(dets), 1)
        self.assertEqual(states[0].confirmed_gesture, GestureType.OPEN_PALM)
        # Pixel at (10, 10) mirrored to (10, 629)
        self.assertTrue(np.array_equal(out[10, 629], np.array([10, 20, 30], dtype=np.uint8)))
        draw_hud(out, fps=60.0, hand_states=states)
        self.assertGreater(int(out.sum()), 1000)


if __name__ == "__main__":
    unittest.main()
