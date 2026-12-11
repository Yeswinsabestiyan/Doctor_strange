"""Tests for Doctor Strange Energy String (pinch-triggered)."""

from __future__ import annotations

import time
import numpy as np
import pytest

from effects.energy_string import EnergyString, FADE_OUT_DURATION, FOLLOW_DELAY, smoothstep
from gestures import GestureType, GestureEventType, GestureEvent, HandGestureState, GestureRecognizer
from pose_classifier import MysticSpell
from effects.manager import EffectsManager
from detector import HandDetection


class TestSmoothstep:
    """Test smoothstep easing function."""

    def test_smoothstep_at_zero(self):
        assert smoothstep(0.0) == 0.0

    def test_smoothstep_at_one(self):
        assert smoothstep(1.0) == 1.0

    def test_smoothstep_at_half(self):
        # smoothstep(0.5) = 0.5 * 0.5 * (3 - 2*0.5) = 0.25 * 2 = 0.5
        assert smoothstep(0.5) == 0.5

    def test_smoothstep_clamped(self):
        assert smoothstep(-0.5) == 0.0
        assert smoothstep(1.5) == 1.0


class TestEnergyString:
    """Test EnergyString behavior: activate, follow, fade-out."""

    def test_activate_sets_anchor_and_follow(self):
        """On activate, anchor and follow should both be set to target."""
        es = EnergyString()
        anchor = (100.0, 200.0)
        target = (150.0, 250.0)

        es.activate(anchor, target, palm_size=80.0)

        assert es.active is True
        assert es.fading is False
        assert es.anchor == anchor
        assert es.follow == target
        assert es.target == target

    def test_deactivate_starts_fade_not_immediate(self):
        """Deactivate should start fade-out, not immediately deactivate."""
        es = EnergyString()
        es.activate((100.0, 200.0), (150.0, 250.0))

        es.deactivate()

        assert es.active is True
        assert es.fading is True
        assert es.fade_timer == FADE_OUT_DURATION

    def test_fade_out_completes_after_duration(self):
        """After FADE_OUT_DURATION, energy string should become inactive."""
        es = EnergyString()
        es.activate((100.0, 200.0), (150.0, 250.0))
        es.deactivate()

        # Advance time by fade duration
        es.update(dt=FADE_OUT_DURATION)

        assert es.active is False
        assert es.fading is False
        assert es.is_visible is False

    def test_fade_out_alpha_decreases(self):
        """Alpha should smoothly decrease during fade-out."""
        es = EnergyString()
        es.activate((100.0, 200.0), (150.0, 250.0))
        es.deactivate()

        # At start of fade, alpha should be near 1.0
        alpha_start = es._get_alpha()
        assert alpha_start > 0.9

        # Halfway through fade
        es.update(dt=FADE_OUT_DURATION / 2)
        alpha_mid = es._get_alpha()
        assert 0.0 < alpha_mid < alpha_start

        # At end of fade
        es.update(dt=FADE_OUT_DURATION / 2)
        alpha_end = es._get_alpha()
        assert alpha_end == 0.0

    def test_follow_point_lags_behind_target(self):
        """Follow point should lag behind moving target with delay."""
        es = EnergyString()
        es.activate((100.0, 100.0), (100.0, 100.0))

        # Move target away
        es.update(dt=0.016, target=(200.0, 100.0))  # ~60fps frame

        # Follow should have moved partially toward target
        assert es.follow[0] > 100.0
        assert es.follow[0] < 200.0
        assert es.target == (200.0, 100.0)

    def test_follow_point_catches_up_over_time(self):
        """Follow point should eventually catch up to stationary target."""
        es = EnergyString()
        es.activate((100.0, 100.0), (100.0, 100.0))

        # Move target
        es.update(dt=0.016, target=(200.0, 100.0))

        # Advance time significantly (more than FOLLOW_DELAY)
        for _ in range(10):
            es.update(dt=0.016, target=(200.0, 100.0))

        # Follow should be very close to target
        assert abs(es.follow[0] - 200.0) < 5.0
        assert abs(es.follow[1] - 100.0) < 5.0

    def test_anchor_stays_fixed_during_follow(self):
        """Anchor point should remain fixed at initial pinch point."""
        es = EnergyString()
        es.activate((100.0, 100.0), (100.0, 100.0))

        # Move target multiple times
        es.update(dt=0.016, target=(150.0, 150.0))
        es.update(dt=0.016, target=(200.0, 200.0))
        es.update(dt=0.016, target=(250.0, 250.0))

        assert es.anchor == (100.0, 100.0)

    def test_is_visible_during_active_and_fade(self):
        """is_visible should be True during active and fading states."""
        es = EnergyString()

        assert es.is_visible is False

        es.activate((100.0, 100.0), (150.0, 150.0))
        assert es.is_visible is True

        es.deactivate()
        assert es.is_visible is True  # Still visible during fade

        es.update(dt=FADE_OUT_DURATION)
        assert es.is_visible is False


class TestEnergyStringIntegration:
    """Test energy string integration with gesture events."""

    def create_mock_hand_state(
        self,
        hand_id: int = 0,
        confirmed_gesture: GestureType = GestureType.PINCH,
        pinch_point: tuple[float, float] = (320.0, 240.0),
        circle_trajectory: tuple = (),
        spell: MysticSpell = MysticSpell.NONE,
    ) -> HandGestureState:
        """Create a mock HandGestureState for testing."""
        return HandGestureState(
            hand_id=hand_id,
            raw_gesture=confirmed_gesture,
            confirmed_gesture=confirmed_gesture,
            events=[],
            palm_center=(320.0, 240.0),
            palm_size=80.0,
            pinch_point=pinch_point,
            index_tip=(350.0, 200.0),
            wrist_point=(300.0, 300.0),
            normalized_pinch_distance=0.3,
            circle_trajectory=circle_trajectory,
            circle_center=None,
            circle_radius=None,
            circle_progress=0.0,
            circle_preview=None,
            circle_status="DRAW A CIRCLE",
            circle_reset_reason=None,
            circle_swept_deg=0.0,
            spell=spell,
            spell_confidence=0.0,
            spell_scores={sp: 0.0 for sp in [
                MysticSpell.NONE, MysticSpell.WARD_SEAL, MysticSpell.MIRROR_DIMENSION,
                MysticSpell.SLING_RING, MysticSpell.ASTRAL_PROJECTION,
                MysticSpell.ELDRITCH_SHIELD, MysticSpell.MYSTICAL_CHANNELING, MysticSpell.FIST
            ]},
        )

    def test_pinch_start_activates_energy_string(self):
        """PINCH_START event should activate energy string with anchor at pinch point."""
        effects = EffectsManager()
        hand_state = self.create_mock_hand_state(confirmed_gesture=GestureType.PINCH)

        event = GestureEvent(
            hand_id=0,
            event_type=GestureEventType.PINCH_START,
            gesture=GestureType.PINCH,
            palm_center=(320.0, 240.0),
            palm_size=80.0,
            pinch_point=(320.0, 240.0),
            index_tip=(350.0, 200.0),
        )

        effects.update(dt=0.016, hand_states=[hand_state], events=[event])

        fx = effects._hand_effects[0]
        assert fx.energy_string.active is True
        assert fx.pinch_anchor == (320.0, 240.0)

    def test_pinch_hold_updates_follow_point(self):
        """PINCH_HOLD should update target (follow point chases it)."""
        effects = EffectsManager()

        # Initial pinch
        hand_state = self.create_mock_hand_state(confirmed_gesture=GestureType.PINCH, pinch_point=(320.0, 240.0))
        event = GestureEvent(
            hand_id=0, event_type=GestureEventType.PINCH_START, gesture=GestureType.PINCH,
            palm_center=(320.0, 240.0), palm_size=80.0, pinch_point=(320.0, 240.0), index_tip=(350.0, 200.0)
        )
        effects.update(dt=0.016, hand_states=[hand_state], events=[event])

        # Move pinch point (simulate hand moving while pinched)
        hand_state2 = self.create_mock_hand_state(confirmed_gesture=GestureType.PINCH, pinch_point=(400.0, 300.0))
        event2 = GestureEvent(
            hand_id=0, event_type=GestureEventType.PINCH_HOLD, gesture=GestureType.PINCH,
            palm_center=(400.0, 300.0), palm_size=80.0, pinch_point=(400.0, 300.0), index_tip=(430.0, 260.0)
        )
        effects.update(dt=0.016, hand_states=[hand_state2], events=[event2])

        fx = effects._hand_effects[0]
        # Target should be updated to new pinch point
        assert fx.energy_string.target == (400.0, 300.0)
        # Anchor should stay at original
        assert fx.energy_string.anchor == (320.0, 240.0)
        # Follow should have moved toward target
        assert fx.energy_string.follow[0] > 320.0
        assert fx.energy_string.follow[0] < 400.0

    def test_pinch_end_starts_fade_out(self):
        """PINCH_END should start fade-out, not immediately hide."""
        effects = EffectsManager()

        hand_state = self.create_mock_hand_state(confirmed_gesture=GestureType.PINCH)
        event = GestureEvent(
            hand_id=0, event_type=GestureEventType.PINCH_START, gesture=GestureType.PINCH,
            palm_center=(320.0, 240.0), palm_size=80.0, pinch_point=(320.0, 240.0), index_tip=(350.0, 200.0)
        )
        effects.update(dt=0.016, hand_states=[hand_state], events=[event])

        # Release pinch
        hand_state2 = self.create_mock_hand_state(confirmed_gesture=GestureType.NONE)
        event2 = GestureEvent(
            hand_id=0, event_type=GestureEventType.PINCH_END, gesture=GestureType.NONE,
            palm_center=(320.0, 240.0), palm_size=80.0, pinch_point=(320.0, 240.0), index_tip=(350.0, 200.0)
        )
        effects.update(dt=0.016, hand_states=[hand_state2], events=[event2])

        fx = effects._hand_effects[0]
        assert fx.energy_string.fading is True
        assert fx.energy_string.active is True  # Still active during fade
        assert fx.pinch_anchor is None  # Anchor cleared on release

    def test_fade_completes_after_release(self):
        """After PINCH_END, energy string should fade out over FADE_OUT_DURATION."""
        effects = EffectsManager()

        hand_state = self.create_mock_hand_state(confirmed_gesture=GestureType.PINCH)
        event = GestureEvent(
            hand_id=0, event_type=GestureEventType.PINCH_START, gesture=GestureType.PINCH,
            palm_center=(320.0, 240.0), palm_size=80.0, pinch_point=(320.0, 240.0), index_tip=(350.0, 200.0)
        )
        effects.update(dt=0.016, hand_states=[hand_state], events=[event])

        hand_state2 = self.create_mock_hand_state(confirmed_gesture=GestureType.NONE)
        event2 = GestureEvent(
            hand_id=0, event_type=GestureEventType.PINCH_END, gesture=GestureType.NONE,
            palm_center=(320.0, 240.0), palm_size=80.0, pinch_point=(320.0, 240.0), index_tip=(350.0, 200.0)
        )
        effects.update(dt=0.016, hand_states=[hand_state2], events=[event2])

        # Advance time by fade duration
        for _ in range(int(FADE_OUT_DURATION / 0.016) + 1):
            effects.update(dt=0.016, hand_states=[hand_state2], events=[])

        fx = effects._hand_effects[0]
        assert fx.energy_string.is_visible is False

    def test_pinch_disabled_during_circle_drawing(self):
        """Pinch should NOT activate energy string when circle is being drawn (POINT with trajectory)."""
        effects = EffectsManager()

        # Simulate POINT gesture with circle trajectory (circle being drawn)
        hand_state = self.create_mock_hand_state(
            confirmed_gesture=GestureType.POINT,
            pinch_point=(320.0, 240.0),  # Pinch distance might be small but gesture is POINT
            circle_trajectory=((300.0, 200.0), (310.0, 190.0), (320.0, 185.0)),  # Active circle trail
        )
        event = GestureEvent(
            hand_id=0, event_type=GestureEventType.POINT_START, gesture=GestureType.POINT,
            palm_center=(320.0, 240.0), palm_size=80.0, pinch_point=(320.0, 240.0), index_tip=(350.0, 200.0)
        )
        effects.update(dt=0.016, hand_states=[hand_state], events=[event])

        fx = effects._hand_effects[0]
        # Energy string should NOT be active during circle drawing
        assert fx.energy_string.is_visible is False
        assert fx.pinch_anchor is None

    def test_pinch_works_after_circle_completes(self):
        """Pinch should work normally after circle drawing is done."""
        effects = EffectsManager()

        # First: circle drawing (POINT with trajectory)
        hand_state = self.create_mock_hand_state(
            confirmed_gesture=GestureType.POINT,
            circle_trajectory=((300.0, 200.0), (310.0, 190.0)),
        )
        event = GestureEvent(
            hand_id=0, event_type=GestureEventType.POINT_START, gesture=GestureType.POINT,
            palm_center=(320.0, 240.0), palm_size=80.0, pinch_point=(320.0, 240.0), index_tip=(350.0, 200.0)
        )
        effects.update(dt=0.016, hand_states=[hand_state], events=[event])

        fx = effects._hand_effects[0]
        assert fx.energy_string.is_visible is False

        # Then: pinch after circle (POINT ended, PINCH started)
        hand_state2 = self.create_mock_hand_state(
            confirmed_gesture=GestureType.PINCH,
            circle_trajectory=(),  # No circle trail
        )
        event2 = GestureEvent(
            hand_id=0, event_type=GestureEventType.PINCH_START, gesture=GestureType.PINCH,
            palm_center=(320.0, 240.0), palm_size=80.0, pinch_point=(320.0, 240.0), index_tip=(350.0, 200.0)
        )
        effects.update(dt=0.016, hand_states=[hand_state2], events=[event2])

        assert fx.energy_string.active is True
        assert fx.energy_string.anchor == (320.0, 240.0)


class TestGestureRecognizerPinch:
    """Test that gesture recognizer produces correct PINCH events."""

    def test_pinch_classification(self):
        """Test that pinch gesture is classified correctly."""
        from gestures import classify_gesture, compute_palm_size

        # Create keypoints with thumb and index tips close together (pinch)
        # Palm size ~40px (wrist[0] to middle_mcp[9])
        keypoints = np.zeros((21, 2), dtype=np.float32)
        keypoints[0] = [320, 300]   # wrist
        keypoints[4] = [340, 260]   # thumb tip - close to index tip
        keypoints[8] = [345, 260]   # index tip - close to thumb tip (pinch)
        keypoints[5] = [330, 270]   # index MCP
        keypoints[9] = [360, 270]   # middle MCP (palm size reference)
        keypoints[13] = [380, 270]  # ring MCP
        keypoints[17] = [400, 270]  # pinky MCP

        # Other fingers: middle, ring, pinky EXTENDED (tips far from wrist)
        # For extended: tip_wrist > pip_wrist * 1.10 AND tip_wrist > 1.40*palm AND tip_mcp > 0.60*palm
        keypoints[12] = [360, 210]  # middle tip (extended upward)
        keypoints[16] = [380, 210]  # ring tip (extended upward)
        keypoints[20] = [400, 210]  # pinky tip (extended upward)

        # PIP joints for extended fingers
        keypoints[6] = [330, 255]   # index PIP
        keypoints[10] = [360, 240]  # middle PIP
        keypoints[14] = [380, 240]  # ring PIP
        keypoints[18] = [400, 240]  # pinky PIP

        # Remaining joints
        keypoints[1] = [325, 290]   # thumb joint 1
        keypoints[2] = [330, 280]   # thumb joint 2
        keypoints[3] = [335, 270]   # thumb joint 3
        keypoints[7] = [335, 250]   # index DIP
        keypoints[11] = [360, 225]  # middle DIP
        keypoints[15] = [380, 225]  # ring DIP
        keypoints[19] = [400, 225]  # pinky DIP

        ps = compute_palm_size(keypoints)
        gesture, dist = classify_gesture(keypoints, palm_size=ps)
        # With middle/ring/pinky extended and pinch distance small, should be PINCH
        assert gesture == GestureType.PINCH, f"Expected PINCH, got {gesture}. pinch_dist={dist}, palm_size={ps}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])