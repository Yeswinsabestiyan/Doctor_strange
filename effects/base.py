"""Base utilities for Doctor Strange visual effects: fade controllers and additive glow."""

from __future__ import annotations

import cv2
import numpy as np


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

    def activate(self) -> None:
        self.active = True

    def deactivate(self) -> None:
        self.active = False

    def update(self, dt: float) -> float:
        dt = max(0.0, float(dt))
        if self.active:
            # Linear progress, then apply smoothstep easing
            raw_alpha = min(1.0, self.alpha + self.fade_in_speed * dt)
            if self.use_smoothstep:
                self.alpha = smoothstep(raw_alpha)
            else:
                self.alpha = raw_alpha
        else:
            # Linear progress, then apply smoothstep easing
            raw_alpha = max(0.0, self.alpha - self.fade_out_speed * dt)
            if self.use_smoothstep:
                self.alpha = smoothstep(raw_alpha)
            else:
                self.alpha = raw_alpha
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
    blur_ksize: tuple[int, int] = (15, 15),
    glow_strength: float = 0.9,
    core_strength: float = 1.0,
) -> np.ndarray:
    """Apply Gaussian-blurred additive glow + crisp effect core onto BGR frame."""
    if not np.any(effect_layer):
        return frame

    kx = blur_ksize[0] | 1
    ky = blur_ksize[1] | 1
    blurred = cv2.GaussianBlur(effect_layer, (kx, ky), 0)

    glow_part = blurred if glow_strength == 1.0 else cv2.convertScaleAbs(blurred, alpha=glow_strength)
    core_part = effect_layer if core_strength == 1.0 else cv2.convertScaleAbs(effect_layer, alpha=core_strength)

    out = cv2.add(frame, glow_part)
    out = cv2.add(out, core_part)
    return out
