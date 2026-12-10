"""Particle data structure and particle manager for mystic sparks."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np

from effects.base import scale_bgr


@dataclass
class Particle:
    """Single glowing spark particle."""

    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    size: float
    color: tuple[int, int, int]  # BGR
    drag: float = 0.96


class ParticleManager:
    """Updates, caps, and renders spark particles onto an effects layer."""

    def __init__(self, max_particles: int = 350, rng: random.Random | None = None) -> None:
        self.max_particles = max_particles
        self.particles: list[Particle] = []
        self._rng = rng or random.Random()

    def spawn(
        self,
        x: float,
        y: float,
        vx: float,
        vy: float,
        life: float = 0.6,
        size: float = 2.5,
        color: tuple[int, int, int] = (30, 145, 255),
        drag: float = 0.96,
    ) -> None:
        if len(self.particles) >= self.max_particles:
            self.particles.pop(0)
        self.particles.append(
            Particle(
                x=float(x),
                y=float(y),
                vx=float(vx),
                vy=float(vy),
                life=float(life),
                max_life=max(float(life), 1e-4),
                size=float(size),
                color=color,
                drag=float(drag),
            )
        )

    def spawn_ring_sparks(
        self,
        center: tuple[float, float],
        radius: float,
        count: int = 4,
        tangential_speed: float = 160.0,
        clockwise: bool = True,
    ) -> None:
        """Spawn tangential orange/gold sparks around a circular perimeter."""
        cx, cy = center
        direction = 1.0 if clockwise else -1.0
        for _ in range(count):
            angle = self._rng.uniform(0.0, math.tau)
            r = radius * self._rng.uniform(0.94, 1.05)
            px = cx + math.cos(angle) * r
            py = cy + math.sin(angle) * r

            tx = -math.sin(angle) * direction
            ty = math.cos(angle) * direction
            radial = self._rng.uniform(-25.0, 45.0)
            speed = tangential_speed * self._rng.uniform(0.65, 1.35)
            vx = tx * speed + math.cos(angle) * radial
            vy = ty * speed + math.sin(angle) * radial + self._rng.uniform(10.0, 50.0)

            color = (
                self._rng.randint(10, 60),
                self._rng.randint(110, 195),
                255,
            )
            self.spawn(
                x=px,
                y=py,
                vx=vx,
                vy=vy,
                life=self._rng.uniform(0.25, 0.55),
                size=self._rng.uniform(1.5, 3.2),
                color=color,
                drag=0.94,
            )

    def spawn_burst(
        self,
        center: tuple[float, float],
        count: int = 16,
        speed_range: tuple[float, float] = (60.0, 220.0),
    ) -> None:
        """Spawn an outward radial spark burst (e.g., on fist collapse)."""
        cx, cy = center
        for _ in range(count):
            angle = self._rng.uniform(0.0, math.tau)
            speed = self._rng.uniform(*speed_range)
            color = (
                self._rng.randint(20, 80),
                self._rng.randint(130, 210),
                255,
            )
            self.spawn(
                x=cx,
                y=cy,
                vx=math.cos(angle) * speed,
                vy=math.sin(angle) * speed,
                life=self._rng.uniform(0.25, 0.55),
                size=self._rng.uniform(1.8, 3.5),
                color=color,
                drag=0.92,
            )

    def update(self, dt: float) -> None:
        """Advance particle physics and drop expired particles."""
        dt = max(0.0, float(dt))
        if dt <= 0.0:
            return

        alive: list[Particle] = []
        frame_factor = dt * 60.0
        for p in self.particles:
            p.life -= dt
            if p.life <= 0.0:
                continue
            damp = p.drag ** frame_factor
            p.vx *= damp
            p.vy = p.vy * damp + 65.0 * dt  # subtle gravity
            p.x += p.vx * dt
            p.y += p.vy * dt
            alive.append(p)
        self.particles = alive

    def render(self, layer: np.ndarray, global_alpha: float = 1.0) -> None:
        """Draw all live particles onto the BGR effect layer."""
        h, w = layer.shape[:2]
        for p in self.particles:
            ix, iy = int(round(p.x)), int(round(p.y))
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                continue
            fade = max(0.0, min(1.0, p.life / p.max_life)) * global_alpha
            col = scale_bgr(p.color, fade)
            radius = max(1, int(round(p.size * (0.5 + 0.5 * fade))))
            cv2.circle(layer, (ix, iy), radius, col, -1, cv2.LINE_AA)
