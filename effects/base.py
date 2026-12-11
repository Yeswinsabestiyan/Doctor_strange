"""Base utilities for Doctor Strange visual effects: fade controllers and additive glow."""

from __future__ import annotations

import math

import cv2
import numpy as np

GLOW_HALF_RES: bool = True
GLOW_DEFAULT_BLUR_KSIZE: tuple[int, int] = (15, 15)


def smooth_lerp(current: float, target: float, speed: float, dt: float) -> float:
    """Frame-rate-independent exponential smoothing toward target."""
    if dt <= 0.0:
        return current
    t = 1.0 - math.exp(-max(0.0, speed) * dt)
    return current + (target - current) * t


def smooth_lerp_point(
    current: tuple[float, float],
    target: tuple[float, float],
    speed: float,
    dt: float,
) -> tuple[float, float]:
    """Frame-rate-independent 2D exponential smoothing toward target point."""
    return (
        smooth_lerp(current[0], target[0], speed, dt),
        smooth_lerp(current[1], target[1], speed, dt),
    )


def smoothstep(x: float) -> float:
    """Smoothstep easing: 3x² - 2x³ for 0 ≤ x ≤ 1."""
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


class FadeController:
    """Smooth fade-in and fade-out controller with smoothstep easing in [0.0, 1.0]."""

    def __init__(
        self,
        fade_in_speed: float = 4.0,
        fade_out_speed: float = 2.8,
        use_smoothstep: bool = True,
    ) -> None:
        self.fade_in_speed = fade_in_speed
        self.fade_out_speed = fade_out_speed
        self.use_smoothstep = use_smoothstep
        self.active = False
        self.alpha = 0.0
        self._progress = 0.0

    def activate(self) -> None:
        self.active = True

    def deactivate(self) -> None:
        self.active = False

    def update(self, dt: float) -> float:
        dt = max(0.0, float(dt))
        if self.active:
            self._progress = min(1.0, self._progress + self.fade_in_speed * dt)
        else:
            self._progress = max(0.0, self._progress - self.fade_out_speed * dt)
        self.alpha = smoothstep(self._progress) if self.use_smoothstep else self._progress
        return self.alpha

    @property
    def is_visible(self) -> bool:
        return self.alpha > 0.005


def scale_bgr(color: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    """Scale a BGR color tuple by alpha in [0, 1]."""
    a = max(0.0, min(1.0, float(alpha)))
    return (
        int(round(color[0] * a)),
        int(round(color[1] * a)),
        int(round(color[2] * a)),
    )


def apply_additive_glow(
    frame: np.ndarray,
    effect_layer: np.ndarray,
    blur_ksize: tuple[int, int] = GLOW_DEFAULT_BLUR_KSIZE,
    glow_strength: float = 0.9,
    core_strength: float = 1.0,
) -> np.ndarray:
    """Apply Gaussian-blurred additive glow (half-res for speed) + crisp effect core onto BGR frame."""
    if not np.any(effect_layer):
        return frame

    h, w = effect_layer.shape[:2]
    if GLOW_HALF_RES and h >= 64 and w >= 64:
        small = cv2.resize(effect_layer, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        kx = max(3, (blur_ksize[0] // 2) | 1)
        ky = max(3, (blur_ksize[1] // 2) | 1)
        blurred_small = cv2.GaussianBlur(small, (kx, ky), 0)
        blurred = cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        kx = blur_ksize[0] | 1
        ky = blur_ksize[1] | 1
        blurred = cv2.GaussianBlur(effect_layer, (kx, ky), 0)

    glow_part = blurred if glow_strength == 1.0 else cv2.convertScaleAbs(blurred, alpha=glow_strength)
    core_part = effect_layer if core_strength == 1.0 else cv2.convertScaleAbs(effect_layer, alpha=core_strength)

    out = cv2.add(frame, glow_part)
    out = cv2.add(out, core_part)
    return out
