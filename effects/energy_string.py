"""Doctor Strange Eldritch energy string with bind-to-hand bracelet & Verlet tail."""

from __future__ import annotations

import math
import random
from enum import Enum

import cv2
import numpy as np

from effects.base import (
    FadeController,
    scale_bgr,
    smooth_lerp,
    smooth_lerp_point,
    smoothstep,
)
from effects.particles import ParticleManager

# Tunable constants for EnergyString state machine & visuals
BIND_DURATION: float = 0.50
ATTACH_RING_RADIUS_FACTOR: float = 0.55
TAIL_SEGMENTS: int = 12
TAIL_STIFFNESS: float = 22.0
TAIL_DAMPING: float = 0.86
DETACH_GRACE: float = 0.40
DISSOLVE_DURATION: float = 0.60
FAST_DISSOLVE_DURATION: float = 0.25
ANCHOR_FOLLOW_SPEED: float = 18.0
SUMMON_SPARK_INTERVAL: float = 1.0 / 30.0
BIND_SPARK_INTERVAL: float = 0.04
ATTACH_SPARK_INTERVAL: float = 0.14
DISSOLVE_SPARK_INTERVAL: float = 0.05

# Doctor Strange orange/gold BGR palette
STRING_COLOR_AURA: tuple[int, int, int] = (20, 120, 255)
STRING_COLOR_MID: tuple[int, int, int] = (65, 200, 255)
STRING_COLOR_RING_ALT: tuple[int, int, int] = (45, 165, 255)
STRING_COLOR_CORE: tuple[int, int, int] = (210, 250, 255)
STRING_COLOR_SPARK: tuple[int, int, int] = (45, 190, 255)


class EnergyStringState(str, Enum):
    """Lifecycle states for the Mystic Energy String."""

    INACTIVE = "INACTIVE"
    SUMMONING = "SUMMONING"
    BINDING = "BINDING"
    ATTACHED = "ATTACHED"
    DISSOLVING = "DISSOLVING"


class EnergyString:
    """Glowing energy strand that stretches on pinch and coils around the hand on release."""

    def __init__(self, segments: int = 28, spawn_interval: float = SUMMON_SPARK_INTERVAL) -> None:
        self.segments = max(8, segments)
        self.fade = FadeController(fade_in_speed=5.0, fade_out_speed=1.0 / max(DISSOLVE_DURATION, 1e-3))
        self.state: EnergyStringState = EnergyStringState.INACTIVE
        self.start: tuple[float, float] = (240.0, 240.0)
        self.end: tuple[float, float] = (400.0, 240.0)
        self.attach_anchor: tuple[float, float] = (320.0, 240.0)
        self.attach_radius: float = 44.0
        self.palm_size: float = 80.0
        self.phase: float = 0.0
        self.amplitude: float = 14.0
        self.spawn_interval = max(1e-3, float(spawn_interval))
        self._spawn_acc: float = 0.0
        self._state_time: float = 0.0
        self._dissolve_duration: float = DISSOLVE_DURATION
        self._bind_from_start: tuple[float, float] = (240.0, 240.0)
        self._bind_from_end: tuple[float, float] = (400.0, 240.0)
        self._tail_pos: np.ndarray | None = None
        self._tail_prev: np.ndarray | None = None
        self._rng = random.Random(1337)

    def _init_tail(self, anchor: tuple[float, float]) -> None:
        n = max(4, TAIL_SEGMENTS)
        pts = np.zeros((n, 2), dtype=np.float32)
        seg_len = max(4.0, self.palm_size * 0.14)
        for i in range(n):
            pts[i, 0] = anchor[0] - i * seg_len * 0.35
            pts[i, 1] = anchor[1] + i * seg_len * 0.85
        self._tail_pos = pts.copy()
        self._tail_prev = pts.copy()

    def activate(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        palm_size: float = 80.0,
    ) -> None:
        """Enter or continue SUMMONING (stretched string between start anchor and pinch tip)."""
        self.state = EnergyStringState.SUMMONING
        self.start = start
        self.end = end
        self.palm_size = max(20.0, float(palm_size))
        self.amplitude = max(6.0, min(28.0, self.palm_size * 0.22))
        self.fade.fade_out_speed = 1.0 / max(DISSOLVE_DURATION, 1e-3)
        self.fade.activate()

    def begin_bind(
        self,
        anchor: tuple[float, float],
        palm_size: float = 80.0,
    ) -> None:
        """Transition from SUMMONING into BINDING toward the releasing hand's wrist/palm."""
        if self.state not in (EnergyStringState.SUMMONING, EnergyStringState.BINDING):
            return
        self.state = EnergyStringState.BINDING
        self._state_time = 0.0
        self._spawn_acc = 0.0
        self._bind_from_start = self.start
        self._bind_from_end = self.end
        self.attach_anchor = anchor
        self.palm_size = max(20.0, float(palm_size))
        self.attach_radius = max(16.0, self.palm_size * ATTACH_RING_RADIUS_FACTOR)
        self.fade.activate()

    def dissolve(self, fast: bool = False) -> None:
        """Transition to DISSOLVING and fade out cleanly."""
        if self.state in (EnergyStringState.INACTIVE, EnergyStringState.DISSOLVING):
            return
        self.state = EnergyStringState.DISSOLVING
        self._state_time = 0.0
        self._spawn_acc = 0.0
        self._dissolve_duration = FAST_DISSOLVE_DURATION if fast else DISSOLVE_DURATION
        self.fade.fade_out_speed = 1.0 / max(self._dissolve_duration, 1e-3)
        self.fade.deactivate()

    def deactivate(self) -> None:
        """Compatibility alias for dissolving cleanly."""
        self.dissolve(fast=False)

    def clone_dissolving(self) -> "EnergyString":
        """Create a fast-dissolving snapshot of an attached string when a new pinch starts."""
        snap = EnergyString(segments=self.segments, spawn_interval=self.spawn_interval)
        snap.state = EnergyStringState.DISSOLVING
        snap.start = self.start
        snap.end = self.end
        snap.attach_anchor = self.attach_anchor
        snap.attach_radius = self.attach_radius
        snap.palm_size = self.palm_size
        snap.phase = self.phase
        snap.amplitude = self.amplitude
        snap._tail_pos = self._tail_pos.copy() if self._tail_pos is not None else None
        snap._tail_prev = self._tail_prev.copy() if self._tail_prev is not None else None
        snap._dissolve_duration = FAST_DISSOLVE_DURATION
        snap.fade.alpha = self.fade.alpha
        snap.fade._progress = self.fade._progress
        snap.fade.fade_out_speed = 1.0 / max(FAST_DISSOLVE_DURATION, 1e-3)
        snap.fade.deactivate()
        return snap

    def _step_tail(self, dt: float) -> None:
        if self._tail_pos is None or self._tail_prev is None:
            self._init_tail(self.attach_anchor)
        assert self._tail_pos is not None and self._tail_prev is not None

        n = len(self._tail_pos)
        seg_len = max(4.0, self.palm_size * 0.14)
        # Anchor point orbits slightly on the wrist ring
        ring_x = self.attach_anchor[0] + self.attach_radius * math.cos(self.phase * 0.7)
        ring_y = self.attach_anchor[1] + self.attach_radius * math.sin(self.phase * 0.7)

        self._tail_pos[0, 0] = ring_x
        self._tail_pos[0, 1] = ring_y
        self._tail_prev[0] = self._tail_pos[0]

        dt_clamped = min(max(dt, 1e-4), 0.05)
        gravity_y = 35.0 * (dt_clamped ** 2)
        stiff = min(0.95, TAIL_STIFFNESS * dt_clamped)

        for i in range(1, n):
            vx = (self._tail_pos[i, 0] - self._tail_prev[i, 0]) * TAIL_DAMPING
            vy = (self._tail_pos[i, 1] - self._tail_prev[i, 1]) * TAIL_DAMPING
            self._tail_prev[i] = self._tail_pos[i]
            self._tail_pos[i, 0] += vx
            self._tail_pos[i, 1] += vy + gravity_y

        # Distance constraints (2 relaxation passes for smooth follow)
        for _ in range(2):
            self._tail_pos[0] = (ring_x, ring_y)
            for i in range(1, n):
                dx = self._tail_pos[i, 0] - self._tail_pos[i - 1, 0]
                dy = self._tail_pos[i, 1] - self._tail_pos[i - 1, 1]
                d = math.hypot(dx, dy)
                if d > 1e-4:
                    corr = (d - seg_len) / d * stiff
                    self._tail_pos[i, 0] -= dx * corr
                    self._tail_pos[i, 1] -= dy * corr

    def update(
        self,
        dt: float,
        start: tuple[float, float] | None = None,
        end: tuple[float, float] | None = None,
        palm_size: float | None = None,
        anchor: tuple[float, float] | None = None,
        particles: ParticleManager | None = None,
    ) -> None:
        dt = max(0.0, float(dt))
        if palm_size is not None:
            self.palm_size = max(20.0, float(palm_size))
            self.amplitude = max(6.0, min(28.0, self.palm_size * 0.22))
            target_r = max(16.0, self.palm_size * ATTACH_RING_RADIUS_FACTOR)
            self.attach_radius = smooth_lerp(self.attach_radius, target_r, ANCHOR_FOLLOW_SPEED, dt)

        if anchor is not None:
            self.attach_anchor = smooth_lerp_point(self.attach_anchor, anchor, ANCHOR_FOLLOW_SPEED, dt)

        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * 11.0) % math.tau
        self._state_time += dt

        if self.state == EnergyStringState.INACTIVE:
            self._spawn_acc = 0.0
            return

        if self.state == EnergyStringState.SUMMONING:
            if start is not None:
                self.start = start
            if end is not None:
                self.end = end
            if alpha > 0.20 and particles is not None:
                self._spawn_acc += dt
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
                            color=STRING_COLOR_SPARK,
                        )
            else:
                self._spawn_acc = 0.0

        elif self.state == EnergyStringState.BINDING:
            raw_u = min(1.0, self._state_time / max(BIND_DURATION, 1e-4))
            u = smoothstep(raw_u)
            swirl_amp = max(12.0, self.palm_size * 0.35) * math.sin(math.pi * u)
            swirl_ang = self.phase + u * math.tau
            sx_swirl = swirl_amp * math.cos(swirl_ang)
            sy_swirl = swirl_amp * math.sin(swirl_ang)

            self.start = (
                self._bind_from_start[0] + (self.attach_anchor[0] - self._bind_from_start[0]) * u + sx_swirl * 0.5,
                self._bind_from_start[1] + (self.attach_anchor[1] - self._bind_from_start[1]) * u + sy_swirl * 0.5,
            )
            self.end = (
                self._bind_from_end[0] + (self.attach_anchor[0] - self._bind_from_end[0]) * u - sx_swirl,
                self._bind_from_end[1] + (self.attach_anchor[1] - self._bind_from_end[1]) * u - sy_swirl,
            )
            if particles is not None:
                self._spawn_acc += dt
                while self._spawn_acc >= BIND_SPARK_INTERVAL:
                    self._spawn_acc -= BIND_SPARK_INTERVAL
                    for _ in range(2):
                        t = self._rng.uniform(0.0, 1.0)
                        px = self.start[0] + (self.end[0] - self.start[0]) * t
                        py = self.start[1] + (self.end[1] - self.start[1]) * t
                        particles.spawn(
                            x=px,
                            y=py,
                            vx=self._rng.uniform(-80.0, 80.0),
                            vy=self._rng.uniform(-80.0, 80.0),
                            life=self._rng.uniform(0.20, 0.38),
                            size=self._rng.uniform(1.8, 3.0),
                            color=STRING_COLOR_SPARK,
                        )
            if raw_u >= 1.0:
                self.state = EnergyStringState.ATTACHED
                self._state_time = 0.0
                self._spawn_acc = 0.0
                self._init_tail(self.attach_anchor)

        elif self.state == EnergyStringState.ATTACHED:
            self._step_tail(dt)
            if particles is not None and alpha > 0.25:
                self._spawn_acc += dt
                while self._spawn_acc >= ATTACH_SPARK_INTERVAL:
                    self._spawn_acc -= ATTACH_SPARK_INTERVAL
                    ang = self._rng.uniform(0.0, math.tau)
                    px = self.attach_anchor[0] + self.attach_radius * math.cos(ang)
                    py = self.attach_anchor[1] + self.attach_radius * math.sin(ang)
                    particles.spawn(
                        x=px,
                        y=py,
                        vx=self._rng.uniform(-35.0, 35.0),
                        vy=self._rng.uniform(-45.0, 15.0),
                        life=self._rng.uniform(0.28, 0.48),
                        size=self._rng.uniform(1.5, 2.5),
                        color=STRING_COLOR_SPARK,
                    )

        elif self.state == EnergyStringState.DISSOLVING:
            if self._tail_pos is not None:
                self._step_tail(dt)
            if particles is not None and alpha > 0.08:
                self._spawn_acc += dt
                while self._spawn_acc >= DISSOLVE_SPARK_INTERVAL:
                    self._spawn_acc -= DISSOLVE_SPARK_INTERVAL
                    ang = self._rng.uniform(0.0, math.tau)
                    particles.spawn(
                        x=self.attach_anchor[0] + self.attach_radius * math.cos(ang),
                        y=self.attach_anchor[1] + self.attach_radius * math.sin(ang),
                        vx=self._rng.uniform(-75.0, 75.0),
                        vy=self._rng.uniform(-75.0, 75.0),
                        life=self._rng.uniform(0.20, 0.36),
                        size=self._rng.uniform(1.5, 2.6),
                        color=STRING_COLOR_SPARK,
                    )
            if not self.fade.is_visible and self._state_time >= self._dissolve_duration:
                self.state = EnergyStringState.INACTIVE
                self._tail_pos = None
                self._tail_prev = None

    @property
    def is_visible(self) -> bool:
        return self.state != EnergyStringState.INACTIVE and self.fade.is_visible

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

    def _render_stretched(self, layer: np.ndarray, alpha: float) -> None:
        pts = self.compute_wave_points()
        if len(pts) < 2:
            return

        crackle_pts = self._wave_points(phase_offset=1.8, amp_scale=0.65)
        aura_col = scale_bgr(STRING_COLOR_AURA, alpha)
        mid_col = scale_bgr(STRING_COLOR_MID, alpha)
        core_col = scale_bgr(STRING_COLOR_CORE, alpha)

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

    def _render_attached(self, layer: np.ndarray, alpha: float) -> None:
        pulse = 0.85 + 0.15 * math.sin(self.phase * 0.6)
        eff_alpha = min(1.0, alpha * pulse)
        cx, cy = int(round(self.attach_anchor[0])), int(round(self.attach_anchor[1]))
        r = max(10, int(round(self.attach_radius)))

        aura_col = scale_bgr(STRING_COLOR_AURA, eff_alpha)
        mid_col = scale_bgr(STRING_COLOR_MID, eff_alpha)
        alt_col = scale_bgr(STRING_COLOR_RING_ALT, eff_alpha * 0.85)
        core_col = scale_bgr(STRING_COLOR_CORE, eff_alpha)

        # Primary rotating bracelet ring
        cv2.circle(layer, (cx, cy), r, aura_col, 5, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), r, mid_col, 2, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), r, core_col, 1, cv2.LINE_AA)

        # Counter-rotating inner thread arc
        ang_deg = math.degrees(-self.phase * 0.85)
        cv2.ellipse(
            layer,
            (cx, cy),
            (max(8, int(r * 0.84)), max(8, int(r * 0.84))),
            ang_deg,
            0.0,
            245.0,
            alt_col,
            2,
            cv2.LINE_AA,
        )

        # Glowing nodes around ring
        for k in range(3):
            a = self.phase * 0.7 + k * (math.tau / 3.0)
            nx = int(round(cx + r * math.cos(a)))
            ny = int(round(cy + r * math.sin(a)))
            cv2.circle(layer, (nx, ny), 3, core_col, -1, cv2.LINE_AA)

        # Verlet trailing tail
        if self._tail_pos is not None and len(self._tail_pos) >= 2:
            tail_pts = np.round(self._tail_pos).astype(np.int32)
            cv2.polylines(layer, [tail_pts], False, aura_col, 4, cv2.LINE_AA)
            cv2.polylines(layer, [tail_pts], False, mid_col, 2, cv2.LINE_AA)
            cv2.polylines(layer, [tail_pts], False, core_col, 1, cv2.LINE_AA)

    def render(self, layer: np.ndarray) -> None:
        alpha = self.fade.alpha
        if alpha <= 0.005 or self.state == EnergyStringState.INACTIVE:
            return

        if self.state in (EnergyStringState.SUMMONING, EnergyStringState.BINDING):
            self._render_stretched(layer, alpha)
        elif self.state in (EnergyStringState.ATTACHED, EnergyStringState.DISSOLVING):
            if self._tail_pos is not None:
                self._render_attached(layer, alpha)
            else:
                self._render_stretched(layer, alpha)
