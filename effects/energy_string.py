"""Doctor Strange Eldritch energy string with animated sine wobble."""

from __future__ import annotations

import math

import cv2
import numpy as np

from effects.base import FadeController, scale_bgr
from effects.particles import ParticleManager


class EnergyString:
    """Glowing energy strand between two endpoints with animated sine wobble."""

    def __init__(self, segments: int = 28) -> None:
        self.segments = max(8, segments)
        self.fade = FadeController(fade_in_speed=5.0, fade_out_speed=3.5)
        self.start: tuple[float, float] = (240.0, 240.0)
        self.end: tuple[float, float] = (400.0, 240.0)
        self.phase: float = 0.0
        self.amplitude: float = 14.0

    def activate(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        palm_size: float = 80.0,
    ) -> None:
        self.start = start
        self.end = end
        self.amplitude = max(6.0, min(28.0, float(palm_size) * 0.20))
        self.fade.activate()

    def deactivate(self) -> None:
        self.fade.deactivate()

    def update(
        self,
        dt: float,
        start: tuple[float, float] | None = None,
        end: tuple[float, float] | None = None,
        palm_size: float | None = None,
        particles: ParticleManager | None = None,
    ) -> None:
        if start is not None:
            self.start = start
        if end is not None:
            self.end = end
        if palm_size is not None:
            self.amplitude = max(6.0, min(28.0, float(palm_size) * 0.20))

        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * 10.0) % math.tau

        if self.fade.active and alpha > 0.25 and particles is not None:
            mx = 0.5 * (self.start[0] + self.end[0])
            my = 0.5 * (self.start[1] + self.end[1])
            particles.spawn(
                x=mx,
                y=my,
                vx=math.cos(self.phase * 2.0) * 55.0,
                vy=math.sin(self.phase * 2.0) * 55.0,
                life=0.32,
                size=2.0,
                color=(40, 180, 255),
            )

    @property
    def is_visible(self) -> bool:
        return self.fade.is_visible

    def compute_wave_points(self) -> np.ndarray:
        """Compute polyline points along the segment with tapered sine wobble."""
        x0, y0 = self.start
        x1, y1 = self.end
        dx = x1 - x0
        dy = y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-3:
            return np.array([[int(round(x0)), int(round(y0))]], dtype=np.int32)

        nx, ny = -dy / length, dx / length
        t = np.linspace(0.0, 1.0, self.segments, dtype=np.float32)
        envelope = np.sin(np.pi * t)
        wobble = (
            np.sin(t * (3.0 * math.tau) - self.phase) * 0.7
            + np.sin(t * (5.0 * math.tau) + self.phase * 1.7) * 0.3
        )
        offset = self.amplitude * self.fade.alpha * envelope * wobble

        px = x0 + dx * t + nx * offset
        py = y0 + dy * t + ny * offset
        return np.stack([np.round(px), np.round(py)], axis=1).astype(np.int32)

    def render(self, layer: np.ndarray) -> None:
        alpha = self.fade.alpha
        if alpha <= 0.005:
            return

        pts = self.compute_wave_points()
        if len(pts) < 2:
            return

        outer_col = scale_bgr((25, 130, 255), alpha)
        inner_col = scale_bgr((170, 240, 255), alpha)

        cv2.polylines(layer, [pts], False, outer_col, 4, cv2.LINE_AA)
        cv2.polylines(layer, [pts], False, inner_col, 2, cv2.LINE_AA)

        sx, sy = int(round(self.start[0])), int(round(self.start[1]))
        ex, ey = int(round(self.end[0])), int(round(self.end[1]))
        cv2.circle(layer, (sx, sy), 5, inner_col, -1, cv2.LINE_AA)
        cv2.circle(layer, (ex, ey), 5, inner_col, -1, cv2.LINE_AA)
