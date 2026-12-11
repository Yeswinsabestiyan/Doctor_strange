"""Doctor Strange energy string with delayed follow point and fade-out."""

from __future__ import annotations

import cv2
import numpy as np


STRING_COLOR_OUTER: tuple[int, int, int] = (30, 145, 255)
STRING_COLOR_CORE: tuple[int, int, int] = (140, 235, 255)

# Fade-out duration after release (seconds)
FADE_OUT_DURATION = 0.12

# Follow point delay (seconds) - how long it takes to catch up
FOLLOW_DELAY = 0.05


def smoothstep(x: float) -> float:
    """Smoothstep easing: 3x² - 2x³ for 0 ≤ x ≤ 1."""
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


class EnergyString:
    """Energy string drawn between pinch anchor and a delayed follow point.

    On pinch start: anchor = pinch point, follow = pinch point
    While pinched: follow point lags behind current pinch point with short delay
    On pinch end: fade out over 0.12s using smoothstep
    """

    def __init__(self) -> None:
        self.active: bool = False
        self.fading: bool = False
        self.fade_timer: float = 0.0
        self.anchor: tuple[float, float] = (240.0, 240.0)      # Pinch start point (fixed)
        self.follow: tuple[float, float] = (400.0, 240.0)      # Delayed follow point
        self.target: tuple[float, float] = (400.0, 240.0)      # Current pinch point (moves with hand)

    def activate(
        self,
        anchor: tuple[float, float],
        target: tuple[float, float],
        palm_size: float = 80.0,
    ) -> None:
        self.anchor = anchor
        self.target = target
        # Only set follow = target on initial activation, not on subsequent updates
        if not self.active and not self.fading:
            self.follow = target
        self.active = True
        self.fading = False
        self.fade_timer = 0.0

    def deactivate(self) -> None:
        """Start fade-out instead of immediate deactivation."""
        if self.active and not self.fading:
            self.fading = True
            self.fade_timer = FADE_OUT_DURATION

    def update(
        self,
        dt: float = 0.0,
        anchor: tuple[float, float] | None = None,
        target: tuple[float, float] | None = None,
        palm_size: float | None = None,
        particles: object | None = None,
    ) -> None:
        if not self.active and not self.fading:
            return

        # Update target (current pinch point) if provided
        if target is not None:
            self.target = target

        # Update anchor if provided (should stay fixed after activation, but allow for safety)
        if anchor is not None:
            self.anchor = anchor

        # Follow point chases target with exponential smoothing (short delay)
        if self.active and not self.fading:
            # Lerp factor based on delay: higher = faster catch-up
            # Using dt/FOLLOW_DELAY as the lerp factor for exponential approach
            lerp_factor = min(1.0, dt / max(FOLLOW_DELAY, 1e-4))
            fx = self.follow[0] + (self.target[0] - self.follow[0]) * lerp_factor
            fy = self.follow[1] + (self.target[1] - self.follow[1]) * lerp_factor
            self.follow = (fx, fy)

        # Handle fade-out timer
        if self.fading:
            self.fade_timer = max(0.0, self.fade_timer - dt)
            if self.fade_timer <= 0.0:
                self.active = False
                self.fading = False

    @property
    def is_visible(self) -> bool:
        return self.active or self.fading

    def _get_alpha(self) -> float:
        """Get current alpha for fade-out (1.0 = fully visible, 0.0 = invisible)."""
        if self.active and not self.fading:
            return 1.0
        if self.fading:
            # Smoothstep fade from 1.0 to 0.0
            progress = 1.0 - (self.fade_timer / FADE_OUT_DURATION)
            return 1.0 - smoothstep(progress)
        return 0.0

    def render(self, frame: np.ndarray) -> None:
        if not self.is_visible:
            return

        alpha = self._get_alpha()
        if alpha <= 0.0:
            return

        p0 = (int(round(self.anchor[0])), int(round(self.anchor[1])))
        p1 = (int(round(self.follow[0])), int(round(self.follow[1])))

        # Apply alpha to colors
        outer_color = tuple(int(c * alpha) for c in STRING_COLOR_OUTER)
        core_color = tuple(int(c * alpha) for c in STRING_COLOR_CORE)

        cv2.line(frame, p0, p1, outer_color, 4, cv2.LINE_AA)
        cv2.line(frame, p0, p1, core_color, 2, cv2.LINE_AA)
        cv2.circle(frame, p0, 5, core_color, -1, cv2.LINE_AA)
        cv2.circle(frame, p1, 5, core_color, -1, cv2.LINE_AA)
