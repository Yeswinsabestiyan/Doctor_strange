"""Doctor Strange layered rotating Mandala Shield effect."""

from __future__ import annotations

import math

import cv2
import numpy as np

from effects.base import FadeController, scale_bgr, smooth_lerp, smooth_lerp_point
from effects.particles import ParticleManager


class MandalaShield:
    """Layered rotating Eldritch mandala shield centered on the open palm."""

    def __init__(self, spawn_interval: float = 1.0 / 30.0, follow_speed: float = 18.0) -> None:
        self.fade = FadeController(fade_in_speed=4.5, fade_out_speed=3.0)
        self.center: tuple[float, float] = (320.0, 240.0)
        self.radius: float = 90.0
        self.angle: float = 0.0
        self.spawn_interval = max(1e-3, float(spawn_interval))
        self.follow_speed = float(follow_speed)
        self._spawn_acc: float = 0.0

    def activate(self, center: tuple[float, float], palm_size: float) -> None:
        was_hidden = not self.fade.is_visible
        target_r = max(45.0, float(palm_size) * 1.50)
        if was_hidden:
            self.center = center
            self.radius = target_r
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
            target_r = max(45.0, float(palm_size) * 1.50)
            self.radius = smooth_lerp(self.radius, target_r, self.follow_speed, dt)
        alpha = self.fade.update(dt)
        self.angle = (self.angle + dt * 1.8) % math.tau
        if self.fade.active and alpha > 0.20 and particles is not None:
            self._spawn_acc += max(0.0, float(dt))
            while self._spawn_acc >= self.spawn_interval:
                self._spawn_acc -= self.spawn_interval
                particles.spawn_ring_sparks(
                    self.center,
                    self.radius,
                    count=3,
                    tangential_speed=125.0,
                    clockwise=True,
                )
        else:
            self._spawn_acc = 0.0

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
        r = max(14, int(round(self.radius * (0.55 + 0.45 * alpha))))

        amber = scale_bgr((30, 155, 255), alpha)
        gold = scale_bgr((90, 220, 255), alpha)
        core = scale_bgr((185, 245, 255), alpha)

        # Layered concentric rings
        cv2.circle(layer, (cx, cy), r, amber, 3, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), int(r * 0.90), gold, 2, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), int(r * 0.68), amber, 1, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), int(r * 0.50), gold, 2, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), int(r * 0.24), core, 2, cv2.LINE_AA)

        # Outer segmented rune arcs
        for i in range(6):
            deg = math.degrees(self.angle * 1.2 + i * (math.tau / 6.0))
            outer_arc_r = max(6, int(r * 1.07))
            cv2.ellipse(layer, (cx, cy), (outer_arc_r, outer_arc_r), 0.0, deg, deg + 36.0, gold, 2, cv2.LINE_AA)

        # Counter-rotating mystic squares (8-point Eldritch star)
        sq_r = r * 0.88
        self._draw_rotated_polygon(layer, 4, sq_r, self.angle, gold, 2)
        self._draw_rotated_polygon(layer, 4, sq_r, -self.angle + math.pi / 4.0, amber, 2)

        # Counter-rotating inner triangles (hexagram) + inner hexagon
        self._draw_rotated_polygon(layer, 3, r * 0.66, self.angle * 1.3, core, 1)
        self._draw_rotated_polygon(layer, 3, r * 0.66, self.angle * 1.3 + math.pi, gold, 1)
        self._draw_rotated_polygon(layer, 6, r * 0.48, -self.angle * 1.5, gold, 1)

        # Radial rune spokes and glowing perimeter nodes
        num_spokes = 12
        for i in range(num_spokes):
            theta = self.angle * 0.5 + i * (math.tau / num_spokes)
            x1 = int(round(cx + r * 0.50 * math.cos(theta)))
            y1 = int(round(cy + r * 0.50 * math.sin(theta)))
            x2 = int(round(cx + r * 0.90 * math.cos(theta)))
            y2 = int(round(cy + r * 0.90 * math.sin(theta)))
            cv2.line(layer, (x1, y1), (x2, y2), amber, 1, cv2.LINE_AA)

            nx = int(round(cx + r * math.cos(theta)))
            ny = int(round(cy + r * math.sin(theta)))
            cv2.circle(layer, (nx, ny), 3, core, -1, cv2.LINE_AA)
