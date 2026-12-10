"""Doctor Strange rotating Mandala Shield effect."""

from __future__ import annotations

import math

import cv2
import numpy as np

from effects.base import FadeController, scale_bgr
from effects.particles import ParticleManager


class MandalaShield:
    """Rotating Eldritch mandala shield centered on the open palm."""

    def __init__(self) -> None:
        self.fade = FadeController(fade_in_speed=4.5, fade_out_speed=3.0)
        self.center: tuple[float, float] = (320.0, 240.0)
        self.radius: float = 90.0
        self.angle: float = 0.0

    def activate(self, center: tuple[float, float], palm_size: float) -> None:
        self.center = center
        self.radius = max(45.0, float(palm_size) * 1.45)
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
            self.radius = max(45.0, float(palm_size) * 1.45)
        alpha = self.fade.update(dt)
        self.angle = (self.angle + dt * 1.6) % math.tau
        if self.fade.active and alpha > 0.25 and particles is not None:
            particles.spawn_ring_sparks(
                self.center,
                self.radius,
                count=2,
                tangential_speed=110.0,
                clockwise=True,
            )

    @property
    def is_visible(self) -> bool:
        return self.fade.is_visible

    def _draw_rotated_polygon(
        self,
        layer: np.ndarray,
        sides: int,
        radius: float,
        angle_offset: float,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        cx, cy = self.center
        pts = np.array(
            [
                [
                    int(round(cx + radius * math.cos(angle_offset + i * math.tau / sides))),
                    int(round(cy + radius * math.sin(angle_offset + i * math.tau / sides))),
                ]
                for i in range(sides)
            ],
            dtype=np.int32,
        )
        cv2.polylines(layer, [pts], True, color, thickness, cv2.LINE_AA)

    def render(self, layer: np.ndarray) -> None:
        alpha = self.fade.alpha
        if alpha <= 0.005:
            return

        cx, cy = int(round(self.center[0])), int(round(self.center[1]))
        r = max(12, int(round(self.radius * (0.6 + 0.4 * alpha))))

        amber = scale_bgr((35, 165, 255), alpha)
        gold = scale_bgr((90, 220, 255), alpha)
        core = scale_bgr((180, 245, 255), alpha)

        # Outer and inner concentric rings
        cv2.circle(layer, (cx, cy), r, amber, 2, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), int(r * 0.86), gold, 2, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), int(r * 0.52), amber, 2, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), int(r * 0.24), core, 1, cv2.LINE_AA)

        # Counter-rotating mystic squares (8-point star)
        sq_r = r * 0.84
        self._draw_rotated_polygon(layer, 4, sq_r, self.angle, gold, 2)
        self._draw_rotated_polygon(layer, 4, sq_r, -self.angle + math.pi / 4.0, amber, 2)

        # Inner hexagon
        self._draw_rotated_polygon(layer, 6, r * 0.50, -self.angle * 1.4, gold, 1)

        # Radial rune spokes and perimeter nodes
        num_spokes = 12
        for i in range(num_spokes):
            theta = self.angle * 0.5 + i * (math.tau / num_spokes)
            x1 = int(round(cx + r * 0.52 * math.cos(theta)))
            y1 = int(round(cy + r * 0.52 * math.sin(theta)))
            x2 = int(round(cx + r * 0.86 * math.cos(theta)))
            y2 = int(round(cy + r * 0.86 * math.sin(theta)))
            cv2.line(layer, (x1, y1), (x2, y2), amber, 1, cv2.LINE_AA)

            nx = int(round(cx + r * math.cos(theta)))
            ny = int(round(cy + r * math.sin(theta)))
            cv2.circle(layer, (nx, ny), 3, core, -1, cv2.LINE_AA)
