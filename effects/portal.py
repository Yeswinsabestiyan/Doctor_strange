"""Doctor Strange circular sling-ring portal with orange sparks."""

from __future__ import annotations

import math

import cv2
import numpy as np

from effects.base import FadeController, scale_bgr
from effects.particles import ParticleManager


class MysticPortal:
    """Swirling circular portal with tangential orange sparks."""

    def __init__(self) -> None:
        self.fade = FadeController(fade_in_speed=3.5, fade_out_speed=2.4)
        self.center: tuple[float, float] = (320.0, 240.0)
        self.radius: float = 95.0
        self.phase: float = 0.0

    def activate(
        self,
        center: tuple[float, float],
        palm_size: float,
        radius: float | None = None,
    ) -> None:
        self.center = center
        target_radius = float(radius) if radius is not None else float(palm_size) * 1.55
        self.radius = max(55.0, target_radius)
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
            self.center = center
        if palm_size is not None:
            self.radius = max(55.0, float(palm_size) * 1.55)
        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * 4.5) % math.tau

        if self.fade.active and alpha > 0.15 and particles is not None:
            effective_r = self.radius * (0.35 + 0.65 * alpha)
            particles.spawn_ring_sparks(
                self.center,
                effective_r,
                count=5,
                tangential_speed=190.0,
                clockwise=True,
            )

    @property
    def is_visible(self) -> bool:
        return self.fade.is_visible

    def render(self, layer: np.ndarray) -> None:
        alpha = self.fade.alpha
        if alpha <= 0.005:
            return

        cx, cy = int(round(self.center[0])), int(round(self.center[1]))
        r = max(14, int(round(self.radius * (0.35 + 0.65 * alpha))))

        deep_orange = scale_bgr((15, 95, 255), alpha)
        bright_orange = scale_bgr((50, 175, 255), alpha)
        hot_core = scale_bgr((170, 240, 255), alpha)

        # Layered portal ring arcs for swirling motion
        cv2.circle(layer, (cx, cy), r, deep_orange, 3, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), max(4, int(r * 0.93)), bright_orange, 2, cv2.LINE_AA)

        num_arcs = 8
        for i in range(num_arcs):
            start_deg = math.degrees(self.phase + i * (math.tau / num_arcs))
            span_deg = 24.0
            cv2.ellipse(
                layer,
                (cx, cy),
                (r, r),
                0.0,
                start_deg,
                start_deg + span_deg,
                hot_core,
                2,
                cv2.LINE_AA,
            )
            inner_r = max(4, int(r * 0.86))
            cv2.ellipse(
                layer,
                (cx, cy),
                (inner_r, inner_r),
                0.0,
                -start_deg,
                -start_deg + 18.0,
                bright_orange,
                1,
                cv2.LINE_AA,
            )
