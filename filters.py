"""One Euro Filter for adaptive landmark smoothing.

Based on the One Euro Filter paper by Casiez et al. (2012):
"1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class OneEuroFilterConfig:
    """Configuration for One Euro Filter.

    min_cutoff: Minimum cutoff frequency at zero speed (Hz)
    beta: Speed coefficient (cutoff increase per unit speed)
    d_cutoff: Derivative cutoff frequency (Hz)
    """
    min_cutoff: float = 1.0
    beta: float = 0.01
    d_cutoff: float = 1.0


class OneEuroFilter:
    """One Euro Filter for 1D signals.

    The filter adapts its cutoff frequency based on the signal's speed,
    providing smoothing for slow movements and responsiveness for fast ones.
    """

    def __init__(
        self,
        freq: float = 30.0,
        min_cutoff: float = 1.0,
        beta: float = 0.01,
        d_cutoff: float = 1.0,
        x0: float = 0.0,
    ) -> None:
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev = x0
        self._dx_prev = 0.0
        self._t_prev: Optional[float] = None
        self._initialized = False

    def _alpha(self, cutoff: float) -> float:
        """Compute smoothing factor from cutoff frequency."""
        tau = 1.0 / (2.0 * np.pi * cutoff)
        te = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def filter(self, x: float, t: Optional[float] = None) -> float:
        """Filter a new value, optionally with timestamp."""
        if not self._initialized:
            self._x_prev = x
            self._t_prev = t
            self._initialized = True
            return x

        # Compute time step when monotonic timestamps are provided; otherwise keep default/last freq
        if t is not None and self._t_prev is not None and t > self._t_prev:
            dt = t - self._t_prev
            if dt > 0:
                self.freq = 1.0 / dt
        if t is not None:
            self._t_prev = t

        # Filter derivative
        dx = (x - self._x_prev) * self.freq
        dx_hat = self._alpha(self.d_cutoff) * dx + (1.0 - self._alpha(self.d_cutoff)) * self._dx_prev

        # Compute cutoff frequency
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)

        # Filter signal
        x_hat = self._alpha(cutoff) * x + (1.0 - self._alpha(cutoff)) * self._x_prev

        # Update state
        self._x_prev = x_hat
        self._dx_prev = dx_hat

        return x_hat

    def reset(self, x0: float = 0.0) -> None:
        """Reset filter state."""
        self._x_prev = x0
        self._dx_prev = 0.0
        self._t_prev = None
        self._initialized = False


class OneEuroFilter2D:
    """One Euro Filter for 2D keypoints (x, y)."""

    def __init__(
        self,
        num_keypoints: int = 21,
        freq: float = 30.0,
        min_cutoff: float = 1.0,
        beta: float = 0.01,
        d_cutoff: float = 1.0,
    ) -> None:
        self.num_keypoints = num_keypoints
        self.filters_x = [
            OneEuroFilter(freq, min_cutoff, beta, d_cutoff, 0.0)
            for _ in range(num_keypoints)
        ]
        self.filters_y = [
            OneEuroFilter(freq, min_cutoff, beta, d_cutoff, 0.0)
            for _ in range(num_keypoints)
        ]
        self._initialized = False

    def filter(self, keypoints: np.ndarray, t: Optional[float] = None) -> np.ndarray:
        """Filter 2D keypoints array of shape (N, 2)."""
        keypoints = np.asarray(keypoints, dtype=np.float32)
        if keypoints.shape[0] != self.num_keypoints or keypoints.shape[1] != 2:
            raise ValueError(f"Expected keypoints shape ({self.num_keypoints}, 2), got {keypoints.shape}")

        if not self._initialized:
            for i in range(self.num_keypoints):
                self.filters_x[i].filter(float(keypoints[i, 0]), t)
                self.filters_y[i].filter(float(keypoints[i, 1]), t)
            self._initialized = True
            return keypoints.copy()

        filtered = np.zeros_like(keypoints)
        for i in range(self.num_keypoints):
            filtered[i, 0] = self.filters_x[i].filter(float(keypoints[i, 0]), t)
            filtered[i, 1] = self.filters_y[i].filter(float(keypoints[i, 1]), t)

        return filtered

    def reset(self, keypoints: Optional[np.ndarray] = None) -> None:
        """Reset all filters."""
        for f in self.filters_x:
            f.reset()
        for f in self.filters_y:
            f.reset()
        self._initialized = False
        if keypoints is not None:
            self.filter(keypoints)


class OneEuroFilterTrack:
    """One Euro Filter track for a single hand with per-keypoint filtering."""

    def __init__(
        self,
        hand_id: int,
        num_keypoints: int = 21,
        freq: float = 30.0,
        min_cutoff: float = 1.0,
        beta: float = 0.01,
        d_cutoff: float = 1.0,
    ) -> None:
        self.hand_id = hand_id
        self.filter = OneEuroFilter2D(
            num_keypoints=num_keypoints,
            freq=freq,
            min_cutoff=min_cutoff,
            beta=beta,
            d_cutoff=d_cutoff,
        )
        self.missed_frames = 0
        self.handedness: Optional[str] = None
        self.handedness_score: float = 1.0
        self.last_world_landmarks = None
        self.keypoint_confs: Optional[np.ndarray] = None

    def update(self, raw_keypoints: np.ndarray, timestamp: Optional[float] = None) -> np.ndarray:
        """Update filter with new raw keypoints and return smoothed keypoints."""
        return self.filter.filter(raw_keypoints, timestamp)

    def reset(self, raw_keypoints: Optional[np.ndarray] = None) -> None:
        """Reset the filter."""
        self.filter.reset(raw_keypoints)
        self.missed_frames = 0