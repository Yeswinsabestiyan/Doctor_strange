"""Doctor Strange circular sling-ring portal with opening animation, ripple, and sparks."""

from __future__ import annotations

import math

import cv2
import numpy as np

from effects.base import FadeController, scale_bgr, smooth_lerp, smooth_lerp_point
from effects.particles import ParticleManager

PORTAL_OPEN_SPEED: float = 2.4
PORTAL_RIPPLE_SPEED: float = 1.6
PORTAL_STAY_DURATION: float = 5.0
PORTAL_FOLLOW_SPEED: float = 16.0
PORTAL_SPAWN_INTERVAL: float = 1.0 / 30.0
PORTAL_MIN_RADIUS: float = 55.0
PORTAL_RADIUS_FACTOR: float = 1.55


class MysticPortal:
    """Swirling circular portal with opening expansion, energy ripple, and orange sparks."""

    def __init__(
        self,
        spawn_interval: float = PORTAL_SPAWN_INTERVAL,
        follow_speed: float = PORTAL_FOLLOW_SPEED,
        stay_duration: float = PORTAL_STAY_DURATION,
    ) -> None:
        self.fade = FadeController(fade_in_speed=3.5, fade_out_speed=2.4)
        self.center: tuple[float, float] = (320.0, 240.0)
        self.radius: float = 95.0
        self.phase: float = 0.0
        self.open_progress: float = 0.0
        self.ripple_progress: float = 1.0
        self.stay_duration = float(stay_duration)
        self._stay_elapsed: float = 0.0
        self.spawn_interval = max(1e-3, float(spawn_interval))
        self.follow_speed = float(follow_speed)
        self._spawn_acc: float = 0.0

    def activate(
        self,
        center: tuple[float, float],
        palm_size: float,
        radius: float | None = None,
    ) -> None:
        was_closed = not self.fade.active and self.fade.alpha < 0.15
        target_radius = max(PORTAL_MIN_RADIUS, float(radius) if radius is not None else float(palm_size) * PORTAL_RADIUS_FACTOR)
        self._stay_elapsed = 0.0
        if was_closed:
            self.center = center
            self.radius = target_radius
            self.open_progress = 0.0
            self.ripple_progress = 0.0
        self.fade.activate()

    def deactivate(self) -> None:
        self.fade.deactivate()

    def update(
        self,
        dt: float,
        center: tuple[float, float] | None = None,
        palm_size: float | None = None,
        particles: ParticleManager | None = None,
    ) -> None:
        if center is not None:
            self.center = smooth_lerp_point(self.center, center, self.follow_speed, dt)
        if palm_size is not None:
            target_r = max(PORTAL_MIN_RADIUS, float(palm_size) * PORTAL_RADIUS_FACTOR)
            self.radius = smooth_lerp(self.radius, target_r, self.follow_speed, dt)

        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * 4.8) % math.tau

        if self.fade.active:
            self._stay_elapsed += max(0.0, float(dt))
            self.open_progress = min(1.0, self.open_progress + dt * PORTAL_OPEN_SPEED)
            if self.ripple_progress < 1.0:
                self.ripple_progress = min(1.0, self.ripple_progress + dt * PORTAL_RIPPLE_SPEED)
            if self.stay_duration > 0.0 and self._stay_elapsed >= self.stay_duration:
                self.fade.deactivate()

        if self.fade.active and alpha > 0.12 and particles is not None:
            self._spawn_acc += max(0.0, float(dt))
            ease = 1.0 - (1.0 - self.open_progress) ** 3
            effective_r = self.radius * (0.25 + 0.75 * ease)
            while self._spawn_acc >= self.spawn_interval:
                self._spawn_acc -= self.spawn_interval
                particles.spawn_ring_sparks(
                    self.center,
                    effective_r,
                    count=7,
                    tangential_speed=210.0,
                    clockwise=True,
                )
        else:
            self._spawn_acc = 0.0

    @property
    def is_visible(self) -> bool:
        return self.fade.is_visible

    def render(self, layer: np.ndarray) -> None:
        alpha = self.fade.alpha
        if alpha <= 0.005:
            return

        cx, cy = int(round(self.center[0])), int(round(self.center[1]))
        ease = 1.0 - (1.0 - self.open_progress) ** 3
        scale = (0.25 + 0.75 * ease) * (0.75 + 0.25 * alpha)
        r = max(14, int(round(self.radius * scale)))

        deep_orange = scale_bgr((15, 95, 255), alpha)
        bright_orange = scale_bgr((45, 175, 255), alpha)
        gold_rim = scale_bgr((100, 215, 255), alpha)
        hot_core = scale_bgr((185, 245, 255), alpha)

        # Subtle expanding energy ripple on portal open
        if 0.0 < self.ripple_progress < 1.0:
            ripple_alpha = alpha * (1.0 - self.ripple_progress) * 0.85
            ripple_r = max(r, int(round(self.radius * (1.0 + 0.65 * self.ripple_progress))))
            ripple_col = scale_bgr((60, 190, 255), ripple_alpha)
            cv2.circle(layer, (cx, cy), ripple_r, ripple_col, 2, cv2.LINE_AA)

        # Outer fiery ring and inner swirling vortex bands
        cv2.circle(layer, (cx, cy), r, deep_orange, 4, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), max(4, int(r * 0.94)), bright_orange, 2, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), max(4, int(r * 0.84)), deep_orange, 1, cv2.LINE_AA)

        num_arcs = 10
        for i in range(num_arcs):
            start_deg = math.degrees(self.phase + i * (math.tau / num_arcs))
            cv2.ellipse(
                layer,
                (cx, cy),
                (r, r),
                0.0,
                start_deg,
                start_deg + 26.0,
                hot_core,
                2,
                cv2.LINE_AA,
            )
            mid_r = max(4, int(r * 0.89))
            cv2.ellipse(
                layer,
                (cx, cy),
                (mid_r, mid_r),
                0.0,
                -start_deg * 1.2,
                -start_deg * 1.2 + 22.0,
                gold_rim,
                2,
                cv2.LINE_AA,
            )
            inner_r = max(4, int(r * 0.78))
            cv2.ellipse(
                layer,
                (cx, cy),
                (inner_r, inner_r),
                0.0,
                start_deg * 1.5,
                start_deg * 1.5 + 16.0,
                bright_orange,
                1,
                cv2.LINE_AA,
            )
