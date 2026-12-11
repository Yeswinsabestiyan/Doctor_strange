"""Doctor Strange Eldritch energy string: clean glowing line on POINT drag."""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

from effects.base import FadeController, scale_bgr, smooth_lerp_point
from effects.particles import ParticleManager

# Named tunable constants
STRING_MIN_DISPLACEMENT_FACTOR: float = 0.80
STRING_SHOW_STRAIGHTNESS: float = 0.70
STRING_HIDE_STRAIGHTNESS: float = 0.45
STRING_CIRCLE_SUPPRESS_DEG: float = 120.0
STRING_CIRCLE_FADE_DURATION: float = 0.15
STRING_STOP_FADE_DURATION: float = 0.30
STRING_DROPOUT_GRACE: float = 0.25
STRING_FOLLOW_SPEED: float = 22.0
STRING_MAX_LENGTH_PX: float = 480.0
STRING_PARTICLE_INTERVAL: float = 0.035
STRING_PULSE_SPEED: float = 6.0

# Doctor Strange orange/gold BGR palette
STRING_COLOR_AURA: tuple[int, int, int] = (20, 120, 255)
STRING_COLOR_MID: tuple[int, int, int] = (65, 200, 255)
STRING_COLOR_CORE: tuple[int, int, int] = (210, 250, 255)
STRING_COLOR_SPARK: tuple[int, int, int] = (45, 190, 255)


class EnergyString:
    """Clean glowing orange/gold energy strand from drag anchor toward fingertip."""

    def __init__(self, spawn_interval: float = STRING_PARTICLE_INTERVAL) -> None:
        self.fade = FadeController(
            fade_in_speed=6.5,
            fade_out_speed=1.0 / max(STRING_STOP_FADE_DURATION, 1e-3),
        )
        self.start: tuple[float, float] = (240.0, 240.0)
        self.end: tuple[float, float] = (400.0, 240.0)
        self._target_end: tuple[float, float] = (400.0, 240.0)
        self.phase: float = 0.0
        self.spawn_interval = max(1e-3, float(spawn_interval))
        self._spawn_acc: float = 0.0
        self._rng = random.Random(1337)

    def _cap_end(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        max_len: float = STRING_MAX_LENGTH_PX,
    ) -> tuple[float, float]:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        dist = math.hypot(dx, dy)
        if dist <= max_len or dist < 1e-6:
            return end
        scale = max_len / dist
        return (start[0] + dx * scale, start[1] + dy * scale)

    def activate(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        palm_size: float = 80.0,
    ) -> None:
        was_hidden = not self.fade.is_visible
        self.start = start
        capped = self._cap_end(start, end)
        self._target_end = capped
        if was_hidden:
            self.end = capped
        self.fade.fade_out_speed = 1.0 / max(STRING_STOP_FADE_DURATION, 1e-3)
        self.fade.activate()

    def fade_out(
        self,
        duration: float = STRING_STOP_FADE_DURATION,
        particles: ParticleManager | None = None,
        end_sparks: int = 0,
    ) -> None:
        was_active = self.fade.active
        self.fade.fade_out_speed = 1.0 / max(float(duration), 1e-3)
        self.fade.deactivate()
        if was_active and particles is not None and end_sparks > 0:
            for _ in range(end_sparks):
                particles.spawn(
                    x=self.end[0] + self._rng.uniform(-5.0, 5.0),
                    y=self.end[1] + self._rng.uniform(-5.0, 5.0),
                    vx=self._rng.uniform(-75.0, 75.0),
                    vy=self._rng.uniform(-75.0, 75.0),
                    life=self._rng.uniform(0.18, 0.34),
                    size=self._rng.uniform(1.6, 2.6),
                    color=STRING_COLOR_SPARK,
                )

    def deactivate(self) -> None:
        self.fade_out(duration=STRING_STOP_FADE_DURATION)

    def update(
        self,
        dt: float,
        start: tuple[float, float] | None = None,
        end: tuple[float, float] | None = None,
        palm_size: float | None = None,
        particles: ParticleManager | None = None,
    ) -> None:
        dt = max(0.0, float(dt))
        if start is not None:
            self.start = start
        if end is not None:
            self._target_end = self._cap_end(self.start, end)
        self.end = smooth_lerp_point(self.end, self._target_end, STRING_FOLLOW_SPEED, dt)

        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * STRING_PULSE_SPEED) % math.tau

        if self.fade.active and alpha > 0.20 and particles is not None:
            dx = self.end[0] - self.start[0]
            dy = self.end[1] - self.start[1]
            length = math.hypot(dx, dy)
            if length > 4.0:
                ux, uy = dx / length, dy / length
                flow_speed = max(140.0, min(360.0, length * 1.4))
                self._spawn_acc += dt
                while self._spawn_acc >= self.spawn_interval:
                    self._spawn_acc -= self.spawn_interval
                    t = self._rng.uniform(0.05, 0.85)
                    px = self.start[0] + dx * t
                    py = self.start[1] + dy * t
                    particles.spawn(
                        x=px + self._rng.uniform(-3.0, 3.0),
                        y=py + self._rng.uniform(-3.0, 3.0),
                        vx=ux * flow_speed + self._rng.uniform(-18.0, 18.0),
                        vy=uy * flow_speed + self._rng.uniform(-18.0, 18.0),
                        life=self._rng.uniform(0.20, 0.36),
                        size=self._rng.uniform(1.6, 2.6),
                        color=STRING_COLOR_SPARK,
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

        h = float(layer.shape[0])
        sx, sy = self.start
        ex, ey = self._cap_end(self.start, self.end, max_len=min(STRING_MAX_LENGTH_PX, h))
        if math.hypot(ex - sx, ey - sy) < 2.0:
            return

        pulse = 0.86 + 0.14 * math.sin(self.phase)
        eff_alpha = min(1.0, alpha * pulse)

        aura_col = scale_bgr(STRING_COLOR_AURA, eff_alpha)
        mid_col = scale_bgr(STRING_COLOR_MID, eff_alpha)
        core_col = scale_bgr(STRING_COLOR_CORE, eff_alpha)

        p0 = (int(round(sx)), int(round(sy)))
        p1 = (int(round(ex)), int(round(ey)))
        cv2.line(layer, p0, p1, aura_col, 7, cv2.LINE_AA)
        cv2.line(layer, p0, p1, mid_col, 3, cv2.LINE_AA)
        cv2.line(layer, p0, p1, core_col, 1, cv2.LINE_AA)

        cv2.circle(layer, p0, 6, aura_col, -1, cv2.LINE_AA)
        cv2.circle(layer, p0, 3, core_col, -1, cv2.LINE_AA)
        cv2.circle(layer, p1, 6, aura_col, -1, cv2.LINE_AA)
        cv2.circle(layer, p1, 3, core_col, -1, cv2.LINE_AA)
