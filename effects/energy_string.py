"""Doctor Strange Eldritch energy string with multi-layer glow, crackle, and sparks."""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

from effects.base import FadeController, scale_bgr
from effects.particles import ParticleManager


class EnergyString:
    """Glowing energy strand between two endpoints with animated sine wobble."""

    def __init__(self, segments: int = 28, spawn_interval: float = 1.0 / 30.0) -> None:
        self.segments = max(8, segments)
        self.fade = FadeController(fade_in_speed=5.0, fade_out_speed=3.5)
        self.start: tuple[float, float] = (240.0, 240.0)
        self.end: tuple[float, float] = (400.0, 240.0)
        self.phase: float = 0.0
        self.amplitude: float = 14.0
        self.spawn_interval = max(1e-3, float(spawn_interval))
        self._spawn_acc: float = 0.0
        self._rng = random.Random(1337)

    def activate(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        palm_size: float = 80.0,
    ) -> None:
        self.start = start
        self.end = end
        self.amplitude = max(6.0, min(28.0, float(palm_size) * 0.22))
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
            self.amplitude = max(6.0, min(28.0, float(palm_size) * 0.22))

        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * 11.0) % math.tau

        if self.fade.active and alpha > 0.20 and particles is not None:
            self._spawn_acc += max(0.0, float(dt))
            while self._spawn_acc >= self.spawn_interval:
                self._spawn_acc -= self.spawn_interval
                for _ in range(3):
                    t = self._rng.uniform(0.1, 0.95)
                    px = self.start[0] + (self.end[0] - self.start[0]) * t
                    py = self.start[1] + (self.end[1] - self.start[1]) * t
                    particles.spawn(
                        x=px + self._rng.uniform(-6.0, 6.0),
                        y=py + self._rng.uniform(-6.0, 6.0),
                        vx=self._rng.uniform(-65.0, 65.0),
                        vy=self._rng.uniform(-65.0, 65.0),
                        life=self._rng.uniform(0.22, 0.42),
                        size=self._rng.uniform(1.6, 2.8),
                        color=(45, 190, 255),
                    )
        else:
            self._spawn_acc = 0.0

    @property
    def is_visible(self) -> bool:
        return self.fade.is_visible

    def _wave_points(self, phase_offset: float, amp_scale: float) -> np.ndarray:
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
            np.sin(t * (3.0 * math.tau) - self.phase + phase_offset) * 0.7
            + np.sin(t * (5.0 * math.tau) + self.phase * 1.7 + phase_offset) * 0.3
        )
        offset = self.amplitude * amp_scale * self.fade.alpha * envelope * wobble

        px = x0 + dx * t + nx * offset
        py = y0 + dy * t + ny * offset
        return np.stack([np.round(px), np.round(py)], axis=1).astype(np.int32)

    def compute_wave_points(self) -> np.ndarray:
        """Compute primary polyline points along the segment with tapered sine wobble."""
        return self._wave_points(phase_offset=0.0, amp_scale=1.0)

    def render(self, layer: np.ndarray) -> None:
        alpha = self.fade.alpha
        if alpha <= 0.005:
            return

        pts = self.compute_wave_points()
        if len(pts) < 2:
            return

        crackle_pts = self._wave_points(phase_offset=1.8, amp_scale=0.65)

        aura_col = scale_bgr((20, 120, 255), alpha)
        mid_col = scale_bgr((65, 200, 255), alpha)
        core_col = scale_bgr((210, 250, 255), alpha)

        cv2.polylines(layer, [pts], False, aura_col, 6, cv2.LINE_AA)
        cv2.polylines(layer, [crackle_pts], False, mid_col, 2, cv2.LINE_AA)
        cv2.polylines(layer, [pts], False, mid_col, 3, cv2.LINE_AA)
        cv2.polylines(layer, [pts], False, core_col, 1, cv2.LINE_AA)

        sx, sy = int(round(self.start[0])), int(round(self.start[1]))
        ex, ey = int(round(self.end[0])), int(round(self.end[1]))
        cv2.circle(layer, (sx, sy), 7, aura_col, -1, cv2.LINE_AA)
        cv2.circle(layer, (sx, sy), 4, core_col, -1, cv2.LINE_AA)
        cv2.circle(layer, (ex, ey), 7, aura_col, -1, cv2.LINE_AA)
        cv2.circle(layer, (ex, ey), 4, core_col, -1, cv2.LINE_AA)
