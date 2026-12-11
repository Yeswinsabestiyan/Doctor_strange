"""Additional Doctor Strange spell effects: Ward, Mirror Dimension, Astral, Channeling."""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

from effects.base import FadeController, scale_bgr, smooth_lerp, smooth_lerp_point
from effects.particles import ParticleManager

SPELL_FOLLOW_SPEED: float = 16.0
SPELL_SPAWN_INTERVAL: float = 1.0 / 30.0
WARD_RADIUS_FACTOR: float = 1.45
MIRROR_RADIUS_FACTOR: float = 1.65
ASTRAL_RADIUS_FACTOR: float = 1.50
SPELL_AMBER_BGR: tuple[int, int, int] = (35, 165, 255)
SPELL_GOLD_BGR: tuple[int, int, int] = (110, 225, 255)


class WardBarrier:
    """Defensive barrier with glowing triangular rune frame for WARD SEAL."""

    def __init__(self, spawn_interval: float = SPELL_SPAWN_INTERVAL) -> None:
        self.fade = FadeController(fade_in_speed=4.5, fade_out_speed=3.0)
        self.center: tuple[float, float] = (320.0, 240.0)
        self.radius: float = 95.0
        self.phase: float = 0.0
        self.spawn_interval = max(1e-3, float(spawn_interval))
        self._spawn_acc: float = 0.0

    def activate(self, center: tuple[float, float], palm_size: float) -> None:
        if not self.fade.is_visible:
            self.center = center
            self.radius = max(55.0, float(palm_size) * WARD_RADIUS_FACTOR)
        self.fade.activate()

    def deactivate(self) -> None:
        self.fade.deactivate()

    @property
    def is_visible(self) -> bool:
        return self.fade.is_visible

    def update(
        self,
        dt: float,
        center: tuple[float, float] | None = None,
        palm_size: float | None = None,
        particles: ParticleManager | None = None,
    ) -> None:
        if center is not None:
            self.center = smooth_lerp_point(self.center, center, SPELL_FOLLOW_SPEED, dt)
        if palm_size is not None:
            target_r = max(55.0, float(palm_size) * WARD_RADIUS_FACTOR)
            self.radius = smooth_lerp(self.radius, target_r, SPELL_FOLLOW_SPEED, dt)
        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * 1.4) % math.tau
        if self.fade.active and alpha > 0.25 and particles is not None:
            self._spawn_acc += max(0.0, float(dt))
            while self._spawn_acc >= self.spawn_interval:
                self._spawn_acc -= self.spawn_interval
                particles.spawn_ring_sparks(self.center, self.radius, count=2, tangential_speed=95.0)
        else:
            self._spawn_acc = 0.0

    def render(self, layer: np.ndarray) -> None:
        alpha = self.fade.alpha
        if alpha <= 0.005:
            return
        cx, cy = int(round(self.center[0])), int(round(self.center[1]))
        r = max(14, int(round(self.radius * (0.65 + 0.35 * alpha))))

        amber = scale_bgr((35, 165, 255), alpha)
        gold = scale_bgr((110, 225, 255), alpha)
        core = scale_bgr((200, 250, 255), alpha)

        cv2.circle(layer, (cx, cy), r, amber, 2, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), int(r * 0.85), gold, 1, cv2.LINE_AA)

        # Inscribed ward triangle + inverted protective triangle
        for rot, col, thick in ((-math.pi / 2.0 + self.phase * 0.25, gold, 2), (math.pi / 2.0 - self.phase * 0.25, amber, 2)):
            pts = np.array(
                [
                    [
                        int(round(cx + r * 0.92 * math.cos(rot + i * math.tau / 3.0))),
                        int(round(cy + r * 0.92 * math.sin(rot + i * math.tau / 3.0))),
                    ]
                    for i in range(3)
                ],
                dtype=np.int32,
            )
            cv2.polylines(layer, [pts], True, col, thick, cv2.LINE_AA)

        # Corner rune nodes
        for i in range(3):
            a = -math.pi / 2.0 + self.phase * 0.25 + i * math.tau / 3.0
            cv2.circle(
                layer,
                (int(round(cx + r * 0.92 * math.cos(a))), int(round(cy + r * 0.92 * math.sin(a)))),
                4,
                core,
                -1,
                cv2.LINE_AA,
            )


class MirrorDimensionEffect:
    """Two-hand reality-folding prism & kaleidoscope effect for MIRROR DIMENSION SEAL."""

    def __init__(self, spawn_interval: float = 1.0 / 30.0) -> None:
        self.fade = FadeController(fade_in_speed=4.0, fade_out_speed=2.8)
        self.center_a: tuple[float, float] = (260.0, 240.0)
        self.center_b: tuple[float, float] = (380.0, 240.0)
        self.radius: float = 110.0
        self.phase: float = 0.0
        self.spawn_interval = max(1e-3, float(spawn_interval))
        self._spawn_acc: float = 0.0

    def activate(
        self,
        center_a: tuple[float, float],
        center_b: tuple[float, float],
        palm_size: float,
    ) -> None:
        if not self.fade.is_visible:
            self.center_a = center_a
            self.center_b = center_b
            span = math.hypot(center_b[0] - center_a[0], center_b[1] - center_a[1])
            self.radius = max(75.0, max(span * 0.65, float(palm_size) * MIRROR_RADIUS_FACTOR))
        self.fade.activate()

    def deactivate(self) -> None:
        self.fade.deactivate()

    @property
    def is_visible(self) -> bool:
        return self.fade.is_visible

    def update(
        self,
        dt: float,
        center_a: tuple[float, float] | None = None,
        center_b: tuple[float, float] | None = None,
        palm_size: float | None = None,
        particles: ParticleManager | None = None,
    ) -> None:
        if center_a is not None:
            self.center_a = smooth_lerp_point(self.center_a, center_a, SPELL_FOLLOW_SPEED, dt)
        if center_b is not None:
            self.center_b = smooth_lerp_point(self.center_b, center_b, SPELL_FOLLOW_SPEED, dt)
        if palm_size is not None:
            span = math.hypot(self.center_b[0] - self.center_a[0], self.center_b[1] - self.center_a[1])
            target_r = max(75.0, max(span * 0.65, float(palm_size) * MIRROR_RADIUS_FACTOR))
            self.radius = smooth_lerp(self.radius, target_r, SPELL_FOLLOW_SPEED, dt)
        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * 1.5) % math.tau
        if self.fade.active and alpha > 0.25 and particles is not None:
            self._spawn_acc += max(0.0, float(dt))
            mx = 0.5 * (self.center_a[0] + self.center_b[0])
            my = 0.5 * (self.center_a[1] + self.center_b[1])
            while self._spawn_acc >= self.spawn_interval:
                self._spawn_acc -= self.spawn_interval
                particles.spawn_ring_sparks((mx, my), self.radius * 0.7, count=3, tangential_speed=140.0)
        else:
            self._spawn_acc = 0.0

    def render(self, layer: np.ndarray) -> None:
        alpha = self.fade.alpha
        if alpha <= 0.005:
            return

        mx = int(round(0.5 * (self.center_a[0] + self.center_b[0])))
        my = int(round(0.5 * (self.center_a[1] + self.center_b[1])))
        r = max(18, int(round(self.radius * (0.60 + 0.40 * alpha))))

        crystal = scale_bgr((255, 220, 140), alpha)
        prism = scale_bgr((235, 160, 255), alpha)
        gold = scale_bgr((90, 210, 255), alpha)

        # Nested rotated glass facets
        for sides, rad, ang, col in (
            (6, r, self.phase, crystal),
            (6, r * 0.78, -self.phase * 1.2, prism),
            (4, r * 0.62, self.phase * 1.5, gold),
            (4, r * 0.62, self.phase * 1.5 + math.pi / 4.0, crystal),
        ):
            pts = np.array(
                [
                    [
                        int(round(mx + rad * math.cos(ang + i * math.tau / sides))),
                        int(round(my + rad * math.sin(ang + i * math.tau / sides))),
                    ]
                    for i in range(sides)
                ],
                dtype=np.int32,
            )
            cv2.polylines(layer, [pts], True, col, 2, cv2.LINE_AA)

        # Fracture lines connecting wrists/palms through prism center
        ax, ay = int(round(self.center_a[0])), int(round(self.center_a[1]))
        bx, by = int(round(self.center_b[0])), int(round(self.center_b[1]))
        cv2.line(layer, (ax, ay), (bx, by), prism, 2, cv2.LINE_AA)
        for i in range(6):
            a = self.phase + i * math.tau / 6.0
            cv2.line(
                layer,
                (mx, my),
                (int(round(mx + r * math.cos(a))), int(round(my + r * math.sin(a)))),
                crystal,
                1,
                cv2.LINE_AA,
            )


class AstralProjectionEffect:
    """Ethereal cyan/lavender astral aura rings for ASTRAL PROJECTION SEAL."""

    def __init__(self) -> None:
        self.fade = FadeController(fade_in_speed=4.0, fade_out_speed=2.8)
        self.center: tuple[float, float] = (320.0, 240.0)
        self.radius: float = 95.0
        self.phase: float = 0.0
        self._rng = random.Random(42)
        self.spawn_interval = 1.0 / 30.0
        self._spawn_acc: float = 0.0

    def activate(self, center: tuple[float, float], palm_size: float) -> None:
        if not self.fade.is_visible:
            self.center = center
            self.radius = max(55.0, float(palm_size) * ASTRAL_RADIUS_FACTOR)
        self.fade.activate()

    def deactivate(self) -> None:
        self.fade.deactivate()

    @property
    def is_visible(self) -> bool:
        return self.fade.is_visible

    def update(
        self,
        dt: float,
        center: tuple[float, float] | None = None,
        palm_size: float | None = None,
        particles: ParticleManager | None = None,
    ) -> None:
        if center is not None:
            self.center = smooth_lerp_point(self.center, center, SPELL_FOLLOW_SPEED, dt)
        if palm_size is not None:
            target_r = max(55.0, float(palm_size) * ASTRAL_RADIUS_FACTOR)
            self.radius = smooth_lerp(self.radius, target_r, SPELL_FOLLOW_SPEED, dt)
        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * 2.5) % math.tau
        if self.fade.active and alpha > 0.25 and particles is not None:
            self._spawn_acc += max(0.0, float(dt))
            while self._spawn_acc >= self.spawn_interval:
                self._spawn_acc -= self.spawn_interval
                ang = self._rng.uniform(0.0, math.tau)
                rr = self.radius * self._rng.uniform(0.4, 0.95)
                particles.spawn(
                    x=self.center[0] + rr * math.cos(ang),
                    y=self.center[1] + rr * math.sin(ang),
                    vx=self._rng.uniform(-25.0, 25.0),
                    vy=-self._rng.uniform(40.0, 90.0),
                    life=0.45,
                    size=2.4,
                    color=(255, 220, 120),
                    drag=0.97,
                )
        else:
            self._spawn_acc = 0.0

    def render(self, layer: np.ndarray) -> None:
        alpha = self.fade.alpha
        if alpha <= 0.005:
            return
        cx, cy = int(round(self.center[0])), int(round(self.center[1]))
        r = max(14, int(round(self.radius * (0.6 + 0.4 * alpha))))

        cyan = scale_bgr((255, 225, 90), alpha)
        violet = scale_bgr((245, 140, 195), alpha)
        core = scale_bgr((255, 250, 220), alpha)

        # Pulsing concentric astral echo rings
        for idx, (scale, col) in enumerate(((1.0, cyan), (0.76, violet), (0.50, core))):
            pulse = 1.0 + 0.06 * math.sin(self.phase * 2.0 + idx)
            cv2.circle(layer, (cx, cy), max(4, int(round(r * scale * pulse))), col, 2, cv2.LINE_AA)

        # Floating astral crescent arcs
        for i in range(4):
            deg = math.degrees(self.phase + i * math.tau / 4.0)
            cv2.ellipse(layer, (cx, cy), (int(r * 1.08), int(r * 1.08)), 0.0, deg, deg + 40.0, cyan, 2, cv2.LINE_AA)


class MysticalChannelingEffect:
    """Focused energy-channeling core & arcs for MYSTICAL CHANNELING SEAL."""

    def __init__(self) -> None:
        self.fade = FadeController(fade_in_speed=4.5, fade_out_speed=3.0)
        self.center: tuple[float, float] = (320.0, 240.0)
        self.tip: tuple[float, float] = (360.0, 200.0)
        self.radius: float = 70.0
        self.phase: float = 0.0

    def activate(
        self,
        center: tuple[float, float],
        tip: tuple[float, float],
        palm_size: float,
    ) -> None:
        self.center = center
        self.tip = tip
        self.radius = max(40.0, float(palm_size) * 1.10)
        self.fade.activate()

    def deactivate(self) -> None:
        self.fade.deactivate()

    @property
    def is_visible(self) -> bool:
        return self.fade.is_visible

    def update(
        self,
        dt: float,
        center: tuple[float, float] | None = None,
        tip: tuple[float, float] | None = None,
        palm_size: float | None = None,
        particles: ParticleManager | None = None,
    ) -> None:
        if center is not None:
            self.center = center
        if tip is not None:
            self.tip = tip
        if palm_size is not None:
            self.radius = max(40.0, float(palm_size) * 1.10)
        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * 5.0) % math.tau
        if self.fade.active and alpha > 0.20 and particles is not None:
            self._spawn_acc = getattr(self, "_spawn_acc", 0.0) + max(0.0, float(dt))
            interval = 1.0 / 30.0
            while self._spawn_acc >= interval:
                self._spawn_acc -= interval
                particles.spawn_ring_sparks(self.tip, self.radius * 0.42, count=3, tangential_speed=160.0)
        else:
            self._spawn_acc = 0.0

    def render(self, layer: np.ndarray) -> None:
        alpha = self.fade.alpha
        if alpha <= 0.005:
            return
        cx, cy = int(round(self.center[0])), int(round(self.center[1]))
        tx, ty = int(round(self.tip[0])), int(round(self.tip[1]))
        r = max(12, int(round(self.radius * 0.48 * (0.6 + 0.4 * alpha))))

        amber = scale_bgr((35, 165, 255), alpha)
        gold = scale_bgr((95, 225, 255), alpha)
        core = scale_bgr((215, 250, 255), alpha)

        # Channeling conduit from palm focus to extended index fingertip
        cv2.line(layer, (cx, cy), (tx, ty), amber, 4, cv2.LINE_AA)
        cv2.line(layer, (cx, cy), (tx, ty), core, 1, cv2.LINE_AA)

        # Focused spinning sigil at the channeling fingertip
        cv2.circle(layer, (tx, ty), r, amber, 2, cv2.LINE_AA)
        cv2.circle(layer, (tx, ty), max(4, int(r * 0.55)), gold, 2, cv2.LINE_AA)
        cv2.circle(layer, (tx, ty), 5, core, -1, cv2.LINE_AA)
        for i in range(6):
            a = self.phase + i * math.tau / 6.0
            px = int(round(tx + r * 1.18 * math.cos(a)))
            py = int(round(ty + r * 1.18 * math.sin(a)))
            cv2.line(layer, (tx, ty), (px, py), gold, 1, cv2.LINE_AA)
