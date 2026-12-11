"""Doctor Strange Mystic Energy String + Sword with 4-stage interaction.

Stage 1: Summon - Pinch gesture creates energy string, pull to extend
Stage 2: Materialize - Extended string forms Eldritch Sword
Stage 3: Control - Two-handed pinch to grab and manipulate sword
Stage 4: Release - Smooth fade-out animation
"""

from __future__ import annotations

import math
import random
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from effects.base import FadeController, scale_bgr
from effects.particles import ParticleManager


class EnergyStringState(str, Enum):
    """Energy string interaction states."""
    INACTIVE = "INACTIVE"
    SUMMONING = "SUMMONING"       # Stage 1: String extending from pinch
    SWORD_FORMING = "SWORD_FORMING"  # Stage 2: String morphing into sword
    SWORD_ACTIVE = "SWORD_ACTIVE"    # Stage 3: Sword active, controllable
    RELEASING = "RELEASING"      # Stage 4: Fade out


class EnergyString:
    """Mystic Energy String that transforms into Eldritch Sword.

    4-Stage Interaction:
    1. SUMMONING: Pinch creates anchor, pull down extends glowing string
    2. SWORD_FORMING: When extended enough, string crystallizes into sword
    3. SWORD_ACTIVE: Two-handed pinch controls sword position/orientation
    4. RELEASING: Smooth fade with particle dissipation
    """

    # Thresholds
    MIN_EXTENSION_FOR_SWORD = 120.0   # Minimum distance to trigger sword formation
    SWORD_FORMATION_TIME = 0.6        # Seconds for string->sword transition
    MIN_SWORD_LENGTH = 180.0          # Minimum sword length
    MAX_SWORD_LENGTH = 400.0          # Maximum sword length

    def __init__(
        self,
        segments: int = 28,
        spawn_interval: float = 1.0 / 30.0,
    ) -> None:
        self.segments = max(8, segments)
        self.fade = FadeController(fade_in_speed=8.0, fade_out_speed=2.5)

        # Core geometry
        self.start: tuple[float, float] = (240.0, 240.0)
        self.end: tuple[float, float] = (400.0, 240.0)
        self.anchor: tuple[float, float] = (240.0, 240.0)  # Fixed pinch anchor

        # State machine
        self.state: EnergyStringState = EnergyStringState.INACTIVE
        self._state_timer: float = 0.0

        # Animation
        self.phase: float = 0.0
        self.amplitude: float = 14.0
        self.spawn_interval = max(1e-3, float(spawn_interval))
        self._spawn_acc: float = 0.0
        self._rng = random.Random(1337)

        # Sword properties
        self._sword_length: float = 0.0
        self._sword_angle: float = -math.pi / 2  # Pointing up by default
        self._sword_formation_progress: float = 0.0
        self._target_sword_length: float = 0.0
        self._target_sword_angle: float = 0.0

        # Two-hand control
        self._left_hand_pos: Optional[tuple[float, float]] = None
        self._right_hand_pos: Optional[tuple[float, float]] = None
        self._is_two_hand_control: bool = False

        # Visual effects
        self._summon_particles_spawned: bool = False
        self._sword_glow_intensity: float = 0.0
        self._trail_points: list[tuple[float, float]] = []
        self._max_trail_points = 20

    def activate(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        palm_size: float = 80.0,
    ) -> None:
        """Activate energy string at SUMMONING stage."""
        self.anchor = start
        self.start = start
        self.end = end
        self.amplitude = max(6.0, min(28.0, float(palm_size) * 0.22))
        self.fade.activate()
        self.state = EnergyStringState.SUMMONING
        self._state_timer = 0.0
        self._sword_formation_progress = 0.0
        self._summon_particles_spawned = False
        self._sword_glow_intensity = 0.0
        self._trail_points.clear()
        self._is_two_hand_control = False
        self._left_hand_pos = None
        self._right_hand_pos = None

    def deactivate(self) -> None:
        """Begin release animation."""
        if self.state != EnergyStringState.INACTIVE:
            self.state = EnergyStringState.RELEASING
            self._state_timer = 0.0
            self.fade.deactivate()

    def force_deactivate(self) -> None:
        """Immediate deactivation without animation."""
        self.state = EnergyStringState.INACTIVE
        self.fade.deactivate()
        self._sword_glow_intensity = 0.0

    def update(
        self,
        dt: float,
        start: Optional[tuple[float, float]] = None,
        end: Optional[tuple[float, float]] = None,
        palm_size: Optional[float] = None,
        particles: Optional[ParticleManager] = None,
        left_hand_pos: Optional[tuple[float, float]] = None,
        right_hand_pos: Optional[tuple[float, float]] = None,
    ) -> None:
        """Update energy string/sword state and animation."""
        # Update positions
        if start is not None:
            self.start = start
        if end is not None:
            self.end = end
        if palm_size is not None:
            self.amplitude = max(6.0, min(28.0, float(palm_size) * 0.22))

        # Update two-hand control positions
        self._left_hand_pos = left_hand_pos
        self._right_hand_pos = right_hand_pos
        self._is_two_hand_control = left_hand_pos is not None and right_hand_pos is not None

        alpha = self.fade.update(dt)
        self.phase = (self.phase + dt * 11.0) % math.tau
        self._state_timer += dt

        # State machine logic
        self._update_state_machine(dt, particles)

        # Update sword properties based on control
        self._update_sword_geometry()

        # Spawn particles
        self._spawn_particles(dt, particles, alpha)

        # Update trail for release effect
        if self.state == EnergyStringState.SWORD_ACTIVE:
            self._trail_points.append((self.start[0], self.start[1]))
            if len(self._trail_points) > self._max_trail_points:
                self._trail_points.pop(0)
        elif self.state == EnergyStringState.RELEASING:
            if self._trail_points:
                self._trail_points.pop(0)

    def _update_state_machine(
        self,
        dt: float,
        particles: Optional[ParticleManager],
    ) -> None:
        """Handle state transitions and per-state logic."""
        dist = math.hypot(self.end[0] - self.anchor[0], self.end[1] - self.anchor[1])

        if self.state == EnergyStringState.SUMMONING:
            # Stage 1: String extends from anchor as user pulls
            self._target_sword_length = dist
            self._sword_length = dist

            # Check if extended enough to form sword
            if dist >= self.MIN_EXTENSION_FOR_SWORD:
                self.state = EnergyStringState.SWORD_FORMING
                self._state_timer = 0.0
                self._sword_formation_progress = 0.0
                self._target_sword_length = max(self.MIN_SWORD_LENGTH, min(self.MAX_SWORD_LENGTH, dist))

                # Spawn formation particles
                if particles is not None:
                    self._spawn_sword_formation_particles(particles)

        elif self.state == EnergyStringState.SWORD_FORMING:
            # Stage 2: String crystallizes into sword
            progress = min(1.0, self._state_timer / self.SWORD_FORMATION_TIME)
            self._sword_formation_progress = progress
            self._sword_glow_intensity = progress

            # Smoothly transition string length to sword length
            self._sword_length = self._lerp(dist, self._target_sword_length, progress)

            # Calculate sword angle from anchor to end
            dx = self.end[0] - self.anchor[0]
            dy = self.end[1] - self.anchor[1]
            self._sword_angle = math.atan2(dy, dx)

            if progress >= 1.0:
                self.state = EnergyStringState.SWORD_ACTIVE
                self._state_timer = 0.0
                self._sword_glow_intensity = 1.0

        elif self.state == EnergyStringState.SWORD_ACTIVE:
            # Stage 3: Sword active - controllable with two hands
            self._sword_glow_intensity = 1.0

            # If two-hand control, update sword from hand positions
            if self._is_two_hand_control:
                self._update_from_two_hand_control()

        elif self.state == EnergyStringState.RELEASING:
            # Stage 4: Fade out with particle dissipation
            release_progress = min(1.0, self._state_timer / 1.5)  # 1.5s release
            self._sword_glow_intensity = 1.0 - release_progress
            self._sword_length *= (1.0 - release_progress * 0.3)

            if not self.fade.active and release_progress >= 1.0:
                self.state = EnergyStringState.INACTIVE
                self._sword_glow_intensity = 0.0
                self._trail_points.clear()

    def _update_from_two_hand_control(self) -> None:
        """Update sword position/orientation from two pinch points."""
        if self._left_hand_pos is None or self._right_hand_pos is None:
            return

        # Sword center is midpoint between hands
        cx = (self._left_hand_pos[0] + self._right_hand_pos[0]) * 0.5
        cy = (self._left_hand_pos[1] + self._right_hand_pos[1]) * 0.5

        # Sword angle from left to right hand
        dx = self._right_hand_pos[0] - self._left_hand_pos[0]
        dy = self._right_hand_pos[1] - self._left_hand_pos[1]
        self._sword_angle = math.atan2(dy, dx)

        # Sword length based on hand distance (clamped)
        hand_dist = math.hypot(dx, dy)
        self._target_sword_length = max(self.MIN_SWORD_LENGTH, min(self.MAX_SWORD_LENGTH, hand_dist * 1.2))
        self._sword_length = self._lerp(self._sword_length, self._target_sword_length, 0.15)

        # Update start/end for rendering (sword center ± half length along angle)
        half_len = self._sword_length * 0.5
        self.start = (
            cx - math.cos(self._sword_angle) * half_len,
            cy - math.sin(self._sword_angle) * half_len,
        )
        self.end = (
            cx + math.cos(self._sword_angle) * half_len,
            cy + math.sin(self._sword_angle) * half_len,
        )
        self.anchor = self.start  # For trail reference

    def _update_sword_geometry(self) -> None:
        """Update sword geometry based on current state."""
        if self.state == EnergyStringState.SUMMONING:
            # String follows anchor to end
            self._sword_length = math.hypot(self.end[0] - self.anchor[0], self.end[1] - self.anchor[1])
            dx = self.end[0] - self.anchor[0]
            dy = self.end[1] - self.anchor[1]
            if self._sword_length > 1e-3:
                self._sword_angle = math.atan2(dy, dx)

        elif self.state in (EnergyStringState.SWORD_FORMING, EnergyStringState.SWORD_ACTIVE):
            if not self._is_two_hand_control:
                # Single hand control - sword extends from anchor toward end
                dx = self.end[0] - self.anchor[0]
                dy = self.end[1] - self.anchor[1]
                dist = math.hypot(dx, dy)
                if dist > 1e-3:
                    self._sword_angle = math.atan2(dy, dx)
                # Length already managed by state machine

    def _spawn_particles(
        self,
        dt: float,
        particles: Optional[ParticleManager],
        alpha: float,
    ) -> None:
        """Spawn ambient particles based on state."""
        if particles is None or alpha <= 0.15:
            self._spawn_acc = 0.0
            return

        self._spawn_acc += max(0.0, float(dt))

        if self.state == EnergyStringState.SUMMONING:
            # Particles along the extending string
            if self._spawn_acc >= self.spawn_interval:
                self._spawn_acc -= self.spawn_interval
                for _ in range(2):
                    t = self._rng.uniform(0.1, 0.95)
                    px = self.anchor[0] + (self.end[0] - self.anchor[0]) * t
                    py = self.anchor[1] + (self.end[1] - self.anchor[1]) * t
                    particles.spawn(
                        x=px + self._rng.uniform(-8.0, 8.0),
                        y=py + self._rng.uniform(-8.0, 8.0),
                        vx=self._rng.uniform(-40.0, 40.0),
                        vy=self._rng.uniform(-40.0, 40.0),
                        life=self._rng.uniform(0.3, 0.6),
                        size=self._rng.uniform(1.5, 3.0),
                        color=(60, 180, 255),
                    )

        elif self.state in (EnergyStringState.SWORD_FORMING, EnergyStringState.SWORD_ACTIVE):
            # Particles along sword blade
            if self._spawn_acc >= self.spawn_interval * 0.5:  # Faster spawn for sword
                self._spawn_acc -= self.spawn_interval * 0.5
                for _ in range(3):
                    t = self._rng.uniform(0.05, 0.95)
                    # Sword runs from start to end
                    px = self.start[0] + (self.end[0] - self.start[0]) * t
                    py = self.start[1] + (self.end[1] - self.start[1]) * t
                    # Perpendicular offset for blade width
                    perp_x = -math.sin(self._sword_angle)
                    perp_y = math.cos(self._sword_angle)
                    px += self._rng.uniform(-4.0, 4.0) * perp_x
                    py += self._rng.uniform(-4.0, 4.0) * perp_y
                    particles.spawn(
                        x=px + self._rng.uniform(-5.0, 5.0),
                        y=py + self._rng.uniform(-5.0, 5.0),
                        vx=self._rng.uniform(-80.0, 80.0),
                        vy=self._rng.uniform(-80.0, 80.0),
                        life=self._rng.uniform(0.2, 0.5),
                        size=self._rng.uniform(1.8, 3.5),
                        color=(100, 220, 255) if self._sword_glow_intensity > 0.8 else (80, 200, 255),
                    )

        elif self.state == EnergyStringState.RELEASING:
            # Dissipation particles from trail
            if self._spawn_acc >= self.spawn_interval * 0.3:
                self._spawn_acc -= self.spawn_interval * 0.3
                if self._trail_points:
                    tx, ty = self._rng.choice(self._trail_points)
                    particles.spawn(
                        x=tx + self._rng.uniform(-15.0, 15.0),
                        y=ty + self._rng.uniform(-15.0, 15.0),
                        vx=self._rng.uniform(-120.0, 120.0),
                        vy=self._rng.uniform(-120.0, 120.0),
                        life=self._rng.uniform(0.4, 0.8),
                        size=self._rng.uniform(2.0, 4.0),
                        color=(120, 200, 255),
                    )

    def _spawn_sword_formation_particles(self, particles: ParticleManager) -> None:
        """Spawn burst particles when sword forms."""
        for _ in range(20):
            t = self._rng.uniform(0.0, 1.0)
            px = self.anchor[0] + (self.end[0] - self.anchor[0]) * t
            py = self.anchor[1] + (self.end[1] - self.anchor[1]) * t
            angle = self._rng.uniform(0, math.tau)
            speed = self._rng.uniform(150.0, 300.0)
            particles.spawn(
                x=px,
                y=py,
                vx=math.cos(angle) * speed,
                vy=math.sin(angle) * speed,
                life=self._rng.uniform(0.5, 1.0),
                size=self._rng.uniform(2.5, 5.0),
                color=(150, 240, 255),
            )

    @staticmethod
    def _lerp(a: float, b: float, t: float) -> float:
        return a + (b - a) * t

    @property
    def is_visible(self) -> bool:
        return self.fade.is_visible or self.state != EnergyStringState.INACTIVE

    @property
    def is_sword_active(self) -> bool:
        return self.state in (EnergyStringState.SWORD_ACTIVE, EnergyStringState.SWORD_FORMING)

    @property
    def extension_distance(self) -> float:
        """Current extension distance from anchor."""
        return math.hypot(self.end[0] - self.anchor[0], self.end[1] - self.anchor[1])

    def _wave_points(self, phase_offset: float, amp_scale: float) -> np.ndarray:
        """Generate wavy points for string phase."""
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

    def _sword_polygon_points(self) -> np.ndarray:
        """Generate sword blade polygon points."""
        # Sword runs from start to end
        x0, y0 = self.start
        x1, y1 = self.end
        dx = x1 - x0
        dy = y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-3:
            return np.array([[int(round(x0)), int(round(y0))]], dtype=np.int32)

        # Unit vectors
        ux, uy = dx / length, dy / length  # Along blade
        nx, ny = -uy, ux  # Perpendicular (normal)

        # Blade width profile - wider at base, narrow at tip
        t = np.linspace(0.0, 1.0, self.segments, dtype=np.float32)
        # Tip at t=1, base at t=0
        width_profile = 1.0 - t * 0.85  # 1.0 at base, 0.15 at tip
        base_width = 8.0 * self.fade.alpha * self._sword_glow_intensity

        # Blade edges
        edge1_x = x0 + ux * length * t + nx * width_profile * base_width
        edge1_y = y0 + uy * length * t + ny * width_profile * base_width
        edge2_x = x0 + ux * length * t - nx * width_profile * base_width
        edge2_y = y0 + uy * length * t - ny * width_profile * base_width

        # Tip point
        tip_x = x1
        tip_y = y1

        # Combine into polygon: base -> edge1 -> tip -> edge2 (reversed) -> base
        poly_x = np.concatenate([
            [x0], edge1_x, [tip_x], edge2_x[::-1]
        ])
        poly_y = np.concatenate([
            [y0], edge1_y, [tip_y], edge2_y[::-1]
        ])

        return np.stack([np.round(poly_x), np.round(poly_y)], axis=1).astype(np.int32)

    def _hilt_points(self) -> np.ndarray:
        """Generate hilt/guard points at sword base."""
        x0, y0 = self.start
        length = self._sword_length
        if length < 1e-3:
            return np.array([[int(round(x0)), int(round(y0))]], dtype=np.int32)

        ux, uy = math.cos(self._sword_angle), math.sin(self._sword_angle)
        nx, ny = -uy, ux

        # Hilt extends behind the start point (opposite to blade direction)
        hilt_length = 15.0 * self.fade.alpha
        guard_width = 22.0 * self.fade.alpha

        points = [
            (x0 - ux * hilt_length + nx * guard_width, y0 - uy * hilt_length + ny * guard_width),  # Guard left
            (x0 + nx * 6.0, y0 + ny * 6.0),  # Grip left
            (x0 - ux * hilt_length, y0 - uy * hilt_length),  # Pommel
            (x0 - nx * 6.0, y0 - ny * 6.0),  # Grip right
            (x0 - ux * hilt_length - nx * guard_width, y0 - uy * hilt_length - ny * guard_width),  # Guard right
        ]
        return np.array(points, dtype=np.int32)

    def compute_wave_points(self) -> np.ndarray:
        """Compute primary polyline points (for string phase)."""
        return self._wave_points(phase_offset=0.0, amp_scale=1.0)

    def render(self, layer: np.ndarray) -> None:
        """Render energy string or sword based on state."""
        alpha = self.fade.alpha
        if alpha <= 0.005 or self.state == EnergyStringState.INACTIVE:
            return

        # Color scheme
        base_glow = self._sword_glow_intensity if self.is_sword_active else 1.0

        aura_col = scale_bgr((30, 140, 255), alpha * base_glow)
        mid_col = scale_bgr((80, 210, 255), alpha * base_glow)
        core_col = scale_bgr((220, 250, 255), alpha * base_glow)

        # Sword formation transition color
        if self.state == EnergyStringState.SWORD_FORMING:
            form_alpha = self._sword_formation_progress
            aura_col = scale_bgr(
                (int(30 + 50 * form_alpha), int(140 + 50 * form_alpha), 255),
                alpha
            )
            mid_col = scale_bgr(
                (int(80 + 40 * form_alpha), int(210 + 20 * form_alpha), 255),
                alpha
            )

        if self.state == EnergyStringState.SUMMONING:
            # Render as energy string with wobble
            pts = self.compute_wave_points()
            crackle_pts = self._wave_points(phase_offset=1.8, amp_scale=0.65)

            if len(pts) >= 2:
                cv2.polylines(layer, [pts], False, aura_col, 6, cv2.LINE_AA)
                cv2.polylines(layer, [crackle_pts], False, mid_col, 2, cv2.LINE_AA)
                cv2.polylines(layer, [pts], False, mid_col, 3, cv2.LINE_AA)
                cv2.polylines(layer, [pts], False, core_col, 1, cv2.LINE_AA)

            # Anchor and end glows
            sx, sy = int(round(self.anchor[0])), int(round(self.anchor[1]))
            ex, ey = int(round(self.end[0])), int(round(self.end[1]))
            cv2.circle(layer, (sx, sy), 8, aura_col, -1, cv2.LINE_AA)
            cv2.circle(layer, (sx, sy), 4, core_col, -1, cv2.LINE_AA)
            cv2.circle(layer, (ex, ey), 8, aura_col, -1, cv2.LINE_AA)
            cv2.circle(layer, (ex, ey), 4, core_col, -1, cv2.LINE_AA)

        elif self.state in (EnergyStringState.SWORD_FORMING, EnergyStringState.SWORD_ACTIVE, EnergyStringState.RELEASING):
            # Render as sword
            self._render_sword(layer, aura_col, mid_col, core_col)

            # Render trail during release
            if self.state == EnergyStringState.RELEASING and self._trail_points:
                self._render_trail(layer, aura_col, mid_col, core_col)

    def _render_sword(
        self,
        layer: np.ndarray,
        aura_col: tuple[int, int, int],
        mid_col: tuple[int, int, int],
        core_col: tuple[int, int, int],
    ) -> None:
        """Render the Eldritch Sword."""
        # Blade polygon
        blade_pts = self._sword_polygon_points()
        if len(blade_pts) >= 3:
            # Aura glow (wider)
            cv2.fillPoly(layer, [blade_pts], aura_col)
            # Core blade
            core_pts = self._sword_core_polygon()
            if len(core_pts) >= 3:
                cv2.fillPoly(layer, [core_pts], mid_col)
            # Central highlight
            highlight_pts = self._sword_highlight_polygon()
            if len(highlight_pts) >= 3:
                cv2.fillPoly(layer, [highlight_pts], core_col)

        # Hilt/Guard
        hilt_pts = self._hilt_points()
        if len(hilt_pts) >= 3:
            cv2.fillPoly(layer, [hilt_pts], mid_col)
            cv2.polylines(layer, [hilt_pts], True, core_col, 2, cv2.LINE_AA)

        # Tip glow
        tip_x, tip_y = int(round(self.end[0])), int(round(self.end[1]))
        cv2.circle(layer, (tip_x, tip_y), 6, core_col, -1, cv2.LINE_AA)
        cv2.circle(layer, (tip_x, tip_y), 10, aura_col, 2, cv2.LINE_AA)

        # Pommel glow
        pommel_x = int(round(self.start[0] - math.cos(self._sword_angle) * 15))
        pommel_y = int(round(self.start[1] - math.sin(self._sword_angle) * 15))
        cv2.circle(layer, (pommel_x, pommel_y), 5, mid_col, -1, cv2.LINE_AA)

    def _sword_core_polygon(self) -> np.ndarray:
        """Generate narrower core blade polygon."""
        x0, y0 = self.start
        x1, y1 = self.end
        dx = x1 - x0
        dy = y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-3:
            return np.array([[int(round(x0)), int(round(y0))]], dtype=np.int32)

        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux

        t = np.linspace(0.0, 1.0, self.segments, dtype=np.float32)
        width_profile = (1.0 - t * 0.85) * 0.5  # Half width of main blade
        base_width = 8.0 * self.fade.alpha * self._sword_glow_intensity

        edge1_x = x0 + ux * length * t + nx * width_profile * base_width
        edge1_y = y0 + uy * length * t + ny * width_profile * base_width
        edge2_x = x0 + ux * length * t - nx * width_profile * base_width
        edge2_y = y0 + uy * length * t - ny * width_profile * base_width

        tip_x, tip_y = x1, y1

        poly_x = np.concatenate([[x0], edge1_x, [tip_x], edge2_x[::-1]])
        poly_y = np.concatenate([[y0], edge1_y, [tip_y], edge2_y[::-1]])
        return np.stack([np.round(poly_x), np.round(poly_y)], axis=1).astype(np.int32)

    def _sword_highlight_polygon(self) -> np.ndarray:
        """Generate central highlight line on blade."""
        x0, y0 = self.start
        x1, y1 = self.end
        dx = x1 - x0
        dy = y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-3:
            return np.array([[int(round(x0)), int(round(y0))]], dtype=np.int32)

        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux

        t = np.linspace(0.1, 0.9, max(4, self.segments // 4), dtype=np.float32)
        width_profile = (1.0 - t * 0.8) * 0.15
        base_width = 8.0 * self.fade.alpha * self._sword_glow_intensity

        edge1_x = x0 + ux * length * t + nx * width_profile * base_width
        edge1_y = y0 + uy * length * t + ny * width_profile * base_width
        edge2_x = x0 + ux * length * t - nx * width_profile * base_width
        edge2_y = y0 + uy * length * t - ny * width_profile * base_width

        poly_x = np.concatenate([edge1_x, edge2_x[::-1]])
        poly_y = np.concatenate([edge1_y, edge2_y[::-1]])
        return np.stack([np.round(poly_x), np.round(poly_y)], axis=1).astype(np.int32)

    def _render_trail(
        self,
        layer: np.ndarray,
        aura_col: tuple[int, int, int],
        mid_col: tuple[int, int, int],
        core_col: tuple[int, int, int],
    ) -> None:
        """Render fading trail during release."""
        for i, (tx, ty) in enumerate(self._trail_points):
            progress = i / max(1, len(self._trail_points))
            trail_alpha = self.fade.alpha * progress * 0.5
            if trail_alpha <= 0.02:
                continue
            t_col = scale_bgr((100, 220, 255), trail_alpha)
            c_col = scale_bgr((200, 250, 255), trail_alpha)
            size = int(4 * progress) + 1
            cv2.circle(layer, (int(round(tx)), int(round(ty))), size, t_col, -1, cv2.LINE_AA)
            if size > 1:
                cv2.circle(layer, (int(round(tx)), int(round(ty))), max(1, size - 1), c_col, -1, cv2.LINE_AA)