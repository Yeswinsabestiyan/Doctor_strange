"""Integration tests for main.py pipeline (mirroring, detection, gestures, effects, HUD)."""

from __future__ import annotations

import unittest

import numpy as np

from detector import HandDetector
from effects import EffectsManager
from gestures import GestureRecognizer, GestureType
from main import (
    AppUIState,
    HandCalibrator,
    draw_hud,
    draw_startup_screen,
    handle_keypress,
    process_frame,
    run_app,
)
from tests.test_detector import _FakeModel, _FakeResult
from tests.test_gestures import make_pose, wrap_detection


class TestMainPipeline(unittest.TestCase):
    def test_run_app_fails_cleanly_without_weights(self) -> None:
        self.assertFalse(run_app(model_path="missing_best_weights.pt", backend="yolo"))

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

    def test_calibration_and_keyboard_controls(self) -> None:
        cal = HandCalibrator(target_frames=5)
        cal.start()
        pose = make_pose("OPEN_PALM", scale=110.0)
        det = wrap_detection(pose)
        for i in range(5):
            done = cal.update([det])
            self.assertEqual(done, i == 4)
        self.assertTrue(cal.calibrated)
        self.assertGreater(cal.stability_pct, 80.0)

        ui = AppUIState()
        rec = GestureRecognizer()
        fx = EffectsManager()
        self.assertTrue(handle_keypress(ord("d"), ui, rec, cal, fx))
        self.assertTrue(ui.show_debug)
        self.assertTrue(handle_keypress(ord("t"), ui, rec, cal, fx))
        self.assertTrue(ui.show_test_panel)
        self.assertTrue(handle_keypress(ord("e"), ui, rec, cal, fx))
        self.assertFalse(ui.show_effects)
        self.assertTrue(handle_keypress(ord("s"), ui, rec, cal, fx))
        self.assertEqual(ui.sensitivity_name, "forgiving")
        self.assertTrue(handle_keypress(ord("r"), ui, rec, cal, fx))
        self.assertFalse(cal.calibrated)
        self.assertEqual(ui.sensitivity_name, "balanced")
        self.assertFalse(handle_keypress(ord("q"), ui, rec, cal, fx))

        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        ui.splash_remaining = 0.0
        draw_hud(canvas, fps=30.0, hand_states=[], ui=ui, calibrator=cal, portal_active=False)
        self.assertGreater(int(canvas.sum()), 0)

        canvas2 = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_startup_screen(canvas2, 2.5)
        self.assertGreater(int(canvas2.sum()), 0)

    def test_visible_fingertip_trail_renders_without_debug_mode(self) -> None:
        fake_model = _FakeModel()
        detector = HandDetector(_model=fake_model, ema_alpha=1.0)
        recognizer = GestureRecognizer(debounce_frames=3)
        effects = EffectsManager()
        raw_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        t = 1.0
        for i in range(6):
            t += 0.06
            pose = make_pose("POINT", scale=85.0, offset=(260.0 + i * 18.0, 240.0))
            fake_model.next_results = [
                _FakeResult(
                    xy=np.expand_dims(pose, axis=0),
                    conf=np.array([0.95], dtype=np.float32),
                    xyxy=np.array([[200, 140, 380, 320]], dtype=np.float32),
                )
            ]
            out_no_debug, _, states = process_frame(
                raw_frame,
                detector=detector,
                recognizer=recognizer,
                effects=effects,
                dt=0.06,
                mirror=False,
                show_debug=False,
                show_effects=False,
                timestamp=t,
            )

        self.assertGreaterEqual(len(states[0].circle_trajectory), 2)
        # Trail and fingertip dot are drawn even with show_debug=False and show_effects=False
        self.assertGreater(int(out_no_debug.sum()), 0)
        # Detailed palm center white dot (at palm_center) is NOT drawn when show_debug=False
        pcx, pcy = int(round(states[0].palm_center[0])), int(round(states[0].palm_center[1]))
        self.assertTrue(np.array_equal(out_no_debug[pcy, pcx], np.array([0, 0, 0], dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
