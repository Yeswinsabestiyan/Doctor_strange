"""Unit and rendering benchmark tests for the effects/ package."""

from __future__ import annotations

import time
import unittest

import numpy as np

from effects import (
    AstralProjectionEffect,
    EffectsManager,
    EnergyString,
    FadeController,
    MandalaShield,
    MirrorDimensionEffect,
    MysticalChannelingEffect,
    MysticPortal,
    ParticleManager,
    WardBarrier,
    apply_additive_glow,
)
from gestures import GestureEvent, GestureEventType, GestureType, HandGestureState


class TestEffects(unittest.TestCase):
    def test_fade_controller_smooth_in_and_out(self) -> None:
        fade = FadeController(fade_in_speed=4.0, fade_out_speed=2.0)
        self.assertEqual(fade.alpha, 0.0)
        fade.activate()
        a1 = fade.update(0.1)
        a2 = fade.update(0.15)
        self.assertGreater(a1, 0.0)
        self.assertGreater(a2, a1)
        self.assertAlmostEqual(a2, 1.0, places=5)

        fade.deactivate()
        a3 = fade.update(0.25)
        self.assertLess(a3, 1.0)
        self.assertGreater(a3, 0.0)
        a4 = fade.update(0.5)
        self.assertEqual(a4, 0.0)

    def test_particle_manager_lifecycle(self) -> None:
        pm = ParticleManager(max_particles=50)
        pm.spawn_ring_sparks((320.0, 240.0), radius=80.0, count=10)
        self.assertEqual(len(pm.particles), 10)

        layer = np.zeros((480, 640, 3), dtype=np.uint8)
        pm.render(layer)
        self.assertGreater(int(layer.sum()), 0)

        pm.update(2.0)  # all particles expire (life <= 0.55)
        self.assertEqual(len(pm.particles), 0)

    def test_individual_effects_render_and_glow(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        shield = MandalaShield()
        shield.activate((320.0, 240.0), palm_size=80.0)
        shield.update(0.2)
        shield_layer = np.zeros_like(frame)
        shield.render(shield_layer)
        self.assertGreater(int(shield_layer.sum()), 0)

        portal = MysticPortal()
        portal.activate((320.0, 240.0), palm_size=80.0)
        self.assertEqual(portal.open_progress, 0.0)
        self.assertEqual(portal.ripple_progress, 0.0)
        portal.update(0.2)
        self.assertGreater(portal.open_progress, 0.0)
        self.assertGreater(portal.ripple_progress, 0.0)
        portal_layer = np.zeros_like(frame)
        portal.render(portal_layer)
        self.assertGreater(int(portal_layer.sum()), 0)

        energy = EnergyString()
        energy.activate((200.0, 240.0), (440.0, 240.0), palm_size=80.0)
        energy.update(0.2)
        wave_pts = energy.compute_wave_points()
        # Sine wobble produces non-collinear y variations
        self.assertGreater(int(np.ptp(wave_pts[:, 1])), 0)
        energy_layer = np.zeros_like(frame)
        energy.render(energy_layer)
        self.assertGreater(int(energy_layer.sum()), 0)

        glowed = apply_additive_glow(frame, shield_layer)
        # Gaussian blur spreads glow to pixels outside sharp strokes
        self.assertGreater(int((glowed > 0).sum()), int((shield_layer > 0).sum()))

        for fx_obj in (WardBarrier(), AstralProjectionEffect()):
            fx_obj.activate((320.0, 240.0), 80.0)
            fx_obj.update(0.2)
            l_buf = np.zeros_like(frame)
            fx_obj.render(l_buf)
            self.assertGreater(int(l_buf.sum()), 0)

        ch = MysticalChannelingEffect()
        ch.activate((280.0, 260.0), (360.0, 190.0), 80.0)
        ch.update(0.2)
        ch_buf = np.zeros_like(frame)
        ch.render(ch_buf)
        self.assertGreater(int(ch_buf.sum()), 0)

        md = MirrorDimensionEffect()
        md.activate((250.0, 240.0), (390.0, 240.0), 85.0)
        md.update(0.2)
        md_buf = np.zeros_like(frame)
        md.render(md_buf)
        self.assertGreater(int(md_buf.sum()), 0)

    def test_effects_manager_integration_and_640x480_fps(self) -> None:
        mgr = EffectsManager()
        frame = np.full((480, 640, 3), 20, dtype=np.uint8)

        state = HandGestureState(
            hand_id=0,
            raw_gesture=GestureType.OPEN_PALM,
            confirmed_gesture=GestureType.OPEN_PALM,
            palm_center=(320.0, 240.0),
            palm_size=90.0,
            pinch_point=(300.0, 200.0),
            index_tip=(310.0, 170.0),
        )
        ev = GestureEvent(
            hand_id=0,
            event_type=GestureEventType.PALM_OPEN,
            gesture=GestureType.OPEN_PALM,
            palm_center=(320.0, 240.0),
            palm_size=90.0,
            pinch_point=(300.0, 200.0),
            index_tip=(310.0, 170.0),
        )
        mgr.update(0.033, [state], [ev])

        # Point alone does NOT open portal prematurely; CIRCLE_COMPLETE activates portal
        state_pt = HandGestureState(
            hand_id=1,
            raw_gesture=GestureType.POINT,
            confirmed_gesture=GestureType.POINT,
            palm_center=(480.0, 240.0),
            palm_size=85.0,
            pinch_point=(470.0, 200.0),
            index_tip=(480.0, 180.0),
        )
        ev_pt_start = GestureEvent(
            hand_id=1,
            event_type=GestureEventType.POINT_START,
            gesture=GestureType.POINT,
            palm_center=(480.0, 240.0),
            palm_size=85.0,
            pinch_point=(470.0, 200.0),
            index_tip=(480.0, 180.0),
        )
        mgr.update(0.033, [state, state_pt], [ev_pt_start])
        self.assertFalse(mgr._hand_effects[1].portal.fade.active)

        ev_circle = GestureEvent(
            hand_id=1,
            event_type=GestureEventType.CIRCLE_COMPLETE,
            gesture=GestureType.POINT,
            palm_center=(480.0, 240.0),
            palm_size=85.0,
            pinch_point=(470.0, 200.0),
            index_tip=(480.0, 180.0),
            circle_center=(460.0, 210.0),
            circle_radius=95.0,
        )
        mgr.update(0.033, [state, state_pt], [ev_circle])
        self.assertTrue(mgr._hand_effects[1].portal.fade.active)
        self.assertEqual(mgr._hand_effects[1].portal.center, (460.0, 210.0))
        self.assertAlmostEqual(mgr._hand_effects[1].portal.radius, 95.0)

        # Render 30 frames at 640x480 and check FPS
        t0 = time.perf_counter()
        for _ in range(30):
            mgr.update(0.016, [state, state_pt], [])
            out = mgr.render(frame)
        elapsed = time.perf_counter() - t0
        fps = 30.0 / max(elapsed, 1e-6)
        self.assertGreater(int(out.sum()), int(frame.sum()))
        self.assertGreater(fps, 30.0, f"Expected >30 FPS at 640x480, got {fps:.1f} FPS")

        # FIST fades effects out smoothly
        fist_ev = GestureEvent(
            hand_id=0,
            event_type=GestureEventType.FIST,
            gesture=GestureType.FIST,
            palm_center=(320.0, 240.0),
            palm_size=90.0,
            pinch_point=(300.0, 200.0),
            index_tip=(310.0, 170.0),
        )
        fist_st = HandGestureState(
            hand_id=0,
            raw_gesture=GestureType.FIST,
            confirmed_gesture=GestureType.FIST,
            palm_center=(320.0, 240.0),
            palm_size=90.0,
        )
        mgr.update(0.05, [fist_st], [fist_ev])
        for _ in range(40):
            mgr.update(0.05, [], [])
        self.assertEqual(len(mgr._hand_effects), 0)
        self.assertEqual(len(mgr.particles.particles), 0)

    def test_pinch_start_captures_actual_pinch_point_as_fixed_anchor(self) -> None:
        mgr = EffectsManager()
        start_pinch = (210.0, 185.0)
        palm = (250.0, 260.0)

        st_start = HandGestureState(
            hand_id=0,
            raw_gesture=GestureType.PINCH,
            confirmed_gesture=GestureType.PINCH,
            palm_center=palm,
            palm_size=85.0,
            pinch_point=start_pinch,
            index_tip=start_pinch,
        )
        ev_start = GestureEvent(
            hand_id=0,
            event_type=GestureEventType.PINCH_START,
            gesture=GestureType.PINCH,
            palm_center=palm,
            palm_size=85.0,
            pinch_point=start_pinch,
            index_tip=start_pinch,
        )
        mgr.update(0.03, [st_start], [ev_start])
        self.assertEqual(mgr._hand_effects[0].pinch_anchor, start_pinch)
        self.assertEqual(mgr._hand_effects[0].energy_string.start, start_pinch)

        # Pull hand to new pinch position; anchor must remain fixed at start_pinch
        pulled_pinch = (390.0, 210.0)
        st_hold = HandGestureState(
            hand_id=0,
            raw_gesture=GestureType.PINCH,
            confirmed_gesture=GestureType.PINCH,
            palm_center=(420.0, 280.0),
            palm_size=85.0,
            pinch_point=pulled_pinch,
            index_tip=pulled_pinch,
        )
        ev_hold = GestureEvent(
            hand_id=0,
            event_type=GestureEventType.PINCH_HOLD,
            gesture=GestureType.PINCH,
            palm_center=(420.0, 280.0),
            palm_size=85.0,
            pinch_point=pulled_pinch,
            index_tip=pulled_pinch,
        )
        mgr.update(0.03, [st_hold], [ev_hold])
        self.assertEqual(mgr._hand_effects[0].pinch_anchor, start_pinch)
        self.assertEqual(mgr._hand_effects[0].energy_string.start, start_pinch)
        self.assertEqual(mgr._hand_effects[0].energy_string.end, pulled_pinch)

    def test_fade_controller_completes_across_30_60_120_fps(self) -> None:
        from effects.base import FadeController

        for fps in (30, 60, 120):
            fc = FadeController(fade_in_speed=4.0, fade_out_speed=2.0, use_smoothstep=True)
            dt = 1.0 / fps
            fc.activate()
            for _ in range(int(round(0.25 * fps)) + 1):
                fc.update(dt)
            self.assertAlmostEqual(fc.alpha, 1.0, places=4)

            fc.deactivate()
            for _ in range(int(round(0.50 * fps)) + 1):
                fc.update(dt)
            self.assertAlmostEqual(fc.alpha, 0.0, places=4)

    def test_dropout_grace_retains_then_cleans_up_and_resets_on_return(self) -> None:
        mgr = EffectsManager(dropout_grace_sec=0.20)
        palm = (320.0, 240.0)
        st = HandGestureState(
            hand_id=0,
            raw_gesture=GestureType.OPEN_PALM,
            confirmed_gesture=GestureType.OPEN_PALM,
            palm_center=palm,
            palm_size=90.0,
        )
        ev = GestureEvent(
            hand_id=0,
            event_type=GestureEventType.PALM_OPEN,
            gesture=GestureType.OPEN_PALM,
            palm_center=palm,
            palm_size=90.0,
            pinch_point=palm,
            index_tip=palm,
        )
        mgr.update(0.04, [st], [ev])
        self.assertTrue(mgr._hand_effects[0].shield.fade.active)

        # Missing for 120ms (< 200ms): shield stays active
        for _ in range(3):
            mgr.update(0.04, [], [])
        self.assertTrue(mgr._hand_effects[0].shield.fade.active)

        # Hand returns: missing_time resets to 0
        mgr.update(0.04, [st], [])
        self.assertEqual(mgr._hand_effects[0].missing_time, 0.0)
        self.assertTrue(mgr._hand_effects[0].shield.fade.active)

        # Missing for > 200ms then fade out: deactivates and cleans up
        for _ in range(30):
            mgr.update(0.05, [], [])
        self.assertEqual(len(mgr._hand_effects), 0)

    def test_time_based_particle_spawning_across_fps(self) -> None:
        from effects.particles import ParticleManager
        from effects.shield import MandalaShield

        counts = {}
        for fps in (30, 60):
            shield = MandalaShield()
            pm = ParticleManager()
            shield.activate((320.0, 240.0), 90.0)
            dt = 1.0 / fps
            for _ in range(fps):  # 1.0 second
                shield.update(dt, center=(320.0, 240.0), palm_size=90.0, particles=pm)
                pm.update(dt)
            counts[fps] = len(pm.particles)
        # 60 FPS should not spawn 2x particles compared to 30 FPS
        self.assertLess(abs(counts[60] - counts[30]), 8)

    def test_energy_string_bind_to_hand_lifecycle_and_400px_pull(self) -> None:
        from effects.energy_string import BIND_DURATION, DETACH_GRACE, DISSOLVE_DURATION, EnergyStringState

        mgr = EffectsManager()
        start_pt = (100.0, 240.0)
        far_pt = (500.0, 240.0)  # 400 px pull must remain a string (SUMMONING)
        wrist = (480.0, 280.0)

        st_pinch = HandGestureState(
            hand_id=0,
            raw_gesture=GestureType.PINCH,
            confirmed_gesture=GestureType.PINCH,
            palm_center=far_pt,
            palm_size=90.0,
            pinch_point=start_pt,
            index_tip=start_pt,
            wrist_point=wrist,
        )
        ev_start = GestureEvent(
            hand_id=0,
            event_type=GestureEventType.PINCH_START,
            gesture=GestureType.PINCH,
            palm_center=far_pt,
            palm_size=90.0,
            pinch_point=start_pt,
            index_tip=start_pt,
        )
        mgr.update(0.03, [st_pinch], [ev_start])
        self.assertEqual(mgr._hand_effects[0].energy_string.state, EnergyStringState.SUMMONING)

        # Pull 400 px: must stay SUMMONING
        st_hold = HandGestureState(
            hand_id=0,
            raw_gesture=GestureType.PINCH,
            confirmed_gesture=GestureType.PINCH,
            palm_center=far_pt,
            palm_size=90.0,
            pinch_point=far_pt,
            index_tip=far_pt,
            wrist_point=wrist,
        )
        ev_hold = GestureEvent(
            hand_id=0,
            event_type=GestureEventType.PINCH_HOLD,
            gesture=GestureType.PINCH,
            palm_center=far_pt,
            palm_size=90.0,
            pinch_point=far_pt,
            index_tip=far_pt,
        )
        mgr.update(0.03, [st_hold], [ev_hold])
        self.assertEqual(mgr._hand_effects[0].energy_string.state, EnergyStringState.SUMMONING)

        # Release pinch -> BINDING -> ATTACHED
        st_none = HandGestureState(
            hand_id=0,
            raw_gesture=GestureType.NONE,
            confirmed_gesture=GestureType.NONE,
            palm_center=far_pt,
            palm_size=90.0,
            pinch_point=far_pt,
            index_tip=far_pt,
            wrist_point=wrist,
        )
        ev_end = GestureEvent(
            hand_id=0,
            event_type=GestureEventType.PINCH_END,
            gesture=GestureType.NONE,
            palm_center=far_pt,
            palm_size=90.0,
            pinch_point=far_pt,
            index_tip=far_pt,
        )
        mgr.update(0.03, [st_none], [ev_end])
        self.assertEqual(mgr._hand_effects[0].energy_string.state, EnergyStringState.BINDING)

        steps_bind = int(round(BIND_DURATION / 0.04)) + 2
        for _ in range(steps_bind):
            mgr.update(0.04, [st_none], [])
        self.assertEqual(mgr._hand_effects[0].energy_string.state, EnergyStringState.ATTACHED)
        self.assertTrue(mgr._hand_effects[0].energy_string.is_visible)

        # Short hand loss (< DETACH_GRACE) keeps ATTACHED
        for _ in range(4):  # 0.16s < 0.40s
            mgr.update(0.04, [], [])
        self.assertEqual(mgr._hand_effects[0].energy_string.state, EnergyStringState.ATTACHED)

        # Hand returns, then new pinch starts while ATTACHED -> old fast-dissolves, new is SUMMONING
        mgr.update(0.04, [st_none], [])
        mgr.update(0.04, [st_pinch], [ev_start])
        self.assertEqual(mgr._hand_effects[0].energy_string.state, EnergyStringState.SUMMONING)
        self.assertGreaterEqual(len(mgr._hand_effects[0].dissolving_strings), 1)

        # Release -> bind -> attach, then FIST dismisses to DISSOLVING -> INACTIVE
        mgr.update(0.04, [st_none], [ev_end])
        for _ in range(steps_bind):
            mgr.update(0.04, [st_none], [])
        self.assertEqual(mgr._hand_effects[0].energy_string.state, EnergyStringState.ATTACHED)

        ev_fist = GestureEvent(
            hand_id=0,
            event_type=GestureEventType.FIST,
            gesture=GestureType.FIST,
            palm_center=far_pt,
            palm_size=90.0,
            pinch_point=far_pt,
            index_tip=far_pt,
        )
        mgr.update(0.04, [st_none], [ev_fist])
        self.assertEqual(mgr._hand_effects[0].energy_string.state, EnergyStringState.DISSOLVING)

        for _ in range(int(round(DISSOLVE_DURATION / 0.05)) + 5):
            mgr.update(0.05, [], [])
        self.assertEqual(len(mgr._hand_effects), 0)

        # Prolonged hand loss (> DETACH_GRACE) also dissolves attached string
        mgr.update(0.04, [st_pinch], [ev_start])
        mgr.update(0.04, [st_none], [ev_end])
        for _ in range(steps_bind):
            mgr.update(0.04, [st_none], [])
        self.assertEqual(mgr._hand_effects[0].energy_string.state, EnergyStringState.ATTACHED)
        for _ in range(int(round((DETACH_GRACE + DISSOLVE_DURATION) / 0.05)) + 6):
            mgr.update(0.05, [], [])
        self.assertEqual(len(mgr._hand_effects), 0)


if __name__ == "__main__":
    unittest.main()
