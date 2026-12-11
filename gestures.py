"""Gesture classification, time-based circle detection, and debounced events."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional

import numpy as np

from detector import (
    INDEX_MCP_IDX,
    MIDDLE_MCP_IDX,
    PINKY_MCP_IDX,
    RING_MCP_IDX,
    WRIST_IDX,
    HandDetection,
    compute_palm_center,
    compute_palm_size,
)
from pose_classifier import (
    SIX_SPELLS,
    SPELL_DISPLAY_NAMES,
    MysticPoseClassifier,
    MysticSpell,
)

# Tip & joint indices
THUMB_TIP_IDX = 4
INDEX_PIP_IDX, INDEX_TIP_IDX = 6, 8
MIDDLE_PIP_IDX, MIDDLE_TIP_IDX = 10, 12
RING_PIP_IDX, RING_TIP_IDX = 14, 16
PINKY_PIP_IDX, PINKY_TIP_IDX = 18, 20

FINGER_SPECS: dict[str, tuple[int, int, int]] = {
    "index": (INDEX_MCP_IDX, INDEX_PIP_IDX, INDEX_TIP_IDX),
    "middle": (MIDDLE_MCP_IDX, MIDDLE_PIP_IDX, MIDDLE_TIP_IDX),
    "ring": (RING_MCP_IDX, RING_PIP_IDX, RING_TIP_IDX),
    "pinky": (PINKY_MCP_IDX, PINKY_PIP_IDX, PINKY_TIP_IDX),
}


class GestureType(str, Enum):
    NONE = "NONE"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    PINCH = "PINCH"
    POINT = "POINT"


class GestureEventType(str, Enum):
    PALM_OPEN = "PALM_OPEN"
    FIST = "FIST"
    PINCH_START = "PINCH_START"
    PINCH_HOLD = "PINCH_HOLD"
    PINCH_END = "PINCH_END"
    POINT_START = "POINT_START"
    POINT_END = "POINT_END"
    CIRCLE_COMPLETE = "CIRCLE_COMPLETE"
    SPELL_START = "SPELL_START"
    SPELL_END = "SPELL_END"


SENSITIVITY_LEVELS: tuple[str, ...] = ("strict", "balanced", "forgiving")


# Time-based debounce configuration (seconds)
DEBOUNCE_TIME_SEC = 0.08  # ~80-100ms entry debounce
EXIT_DEBOUNCE_TIME_SEC = 0.25  # ~250ms exit debounce (asymmetric stability)


@dataclass
class CircleConfig:
    """Configurable thresholds for time-based, palm-normalized circle detection."""

    min_trajectory_points: int = 8
    max_trajectory_points: int = 90
    trajectory_window_sec: float = 2.6
    gesture_grace_sec: float = 0.35
    cooldown_sec: float = 0.60
    min_step_norm: float = 0.03
    min_radius_norm: float = 0.55
    max_radius_norm: float = 5.0
    min_arc_length_norm: float = 2.2
    circularity_threshold: float = 0.60
    completion_angle_rad: float = 1.48 * math.pi
    min_winding_ratio: float = 0.72
    max_closure_ratio: float = 1.85
    max_excess_arc_ratio: float = 1.60
    min_smooth_step_ratio: float = 0.65
    min_turn_consistency: float = 0.68
    sensitivity_name: str = "balanced"

    @classmethod
    def from_sensitivity(
        cls,
        level: str = "balanced",
        palm_scale_factor: float = 1.0,
    ) -> "CircleConfig":
        """Build a CircleConfig preset for 'strict', 'balanced', or 'forgiving'."""
        key = level.lower().strip()
        scale = max(0.7, min(1.5, float(palm_scale_factor)))
        if key == "strict":
            return cls(
                min_trajectory_points=10,
                max_trajectory_points=90,
                trajectory_window_sec=2.4,
                gesture_grace_sec=0.25,
                cooldown_sec=0.70,
                min_radius_norm=0.62 * scale,
                min_arc_length_norm=2.6,
                circularity_threshold=0.72,
                completion_angle_rad=1.60 * math.pi,
                min_winding_ratio=0.78,
                max_closure_ratio=1.55,
                max_excess_arc_ratio=1.45,
                min_smooth_step_ratio=0.75,
                min_turn_consistency=0.78,
                sensitivity_name="strict",
            )
        if key == "forgiving":
            return cls(
                min_trajectory_points=7,
                max_trajectory_points=90,
                trajectory_window_sec=3.0,
                gesture_grace_sec=0.45,
                cooldown_sec=0.50,
                min_radius_norm=0.40 * scale,
                min_arc_length_norm=1.8,
                circularity_threshold=0.52,
                completion_angle_rad=1.25 * math.pi,
                min_winding_ratio=0.64,
                max_closure_ratio=2.10,
                max_excess_arc_ratio=1.75,
                min_smooth_step_ratio=0.58,
                min_turn_consistency=0.58,
                sensitivity_name="forgiving",
            )
        return cls(
            min_trajectory_points=8,
            max_trajectory_points=90,
            trajectory_window_sec=2.6,
            gesture_grace_sec=0.35,
            cooldown_sec=0.60,
            min_radius_norm=0.55 * scale,
            min_arc_length_norm=2.2,
            circularity_threshold=0.60,
            completion_angle_rad=1.48 * math.pi,
            min_winding_ratio=0.72,
            max_closure_ratio=1.85,
            max_excess_arc_ratio=1.60,
            min_smooth_step_ratio=0.65,
            min_turn_consistency=0.68,
            sensitivity_name="balanced",
        )


@dataclass
class CircleMatch:
    """Detected completed circular trajectory result."""

    center: tuple[float, float]
    radius: float
    circularity: float
    sweep_rad: float


@dataclass
class CircleProgress:
    """Live circle-tracking diagnostics for visual feedback."""

    progress: float = 0.0  # 0.0..1.0 toward completion
    preview_circle: Optional[tuple[float, float, float]] = None  # (cx, cy, radius)
    status_text: str = "DRAW A CIRCLE"
    reset_reason: Optional[str] = None
    point_count: int = 0
    swept_angle_deg: float = 0.0


@dataclass
class GestureEvent:
    """Debounced gesture state-change/hold event for a tracked hand."""

    hand_id: int
    event_type: GestureEventType
    gesture: GestureType
    palm_center: tuple[float, float]
    palm_size: float
    pinch_point: tuple[float, float]
    index_tip: tuple[float, float]
    circle_center: Optional[tuple[float, float]] = None
    circle_radius: Optional[float] = None
    spell: MysticSpell = MysticSpell.NONE


@dataclass
class HandGestureState:
    """Per-hand gesture recognizer output for the current frame."""

    hand_id: int
    raw_gesture: GestureType
    confirmed_gesture: GestureType
    events: list[GestureEvent] = field(default_factory=list)
    palm_center: tuple[float, float] = (0.0, 0.0)
    palm_size: float = 1.0
    pinch_point: tuple[float, float] = (0.0, 0.0)
    index_tip: tuple[float, float] = (0.0, 0.0)
    wrist_point: Optional[tuple[float, float]] = None
    normalized_pinch_distance: float = 0.0
    circle_trajectory: tuple[tuple[float, float], ...] = ()
    circle_center: Optional[tuple[float, float]] = None
    circle_radius: Optional[float] = None
    circle_progress: float = 0.0
    circle_preview: Optional[tuple[float, float, float]] = None
    circle_status: str = "DRAW A CIRCLE"
    circle_reset_reason: Optional[str] = None
    circle_swept_deg: float = 0.0
    spell: MysticSpell = MysticSpell.NONE
    spell_confidence: float = 0.0
    spell_scores: dict[MysticSpell, float] = field(default_factory=dict)


def _norm_dist(pts: np.ndarray, idx_a: int, idx_b: int, palm_size: float) -> float:
    return float(np.linalg.norm(pts[idx_a] - pts[idx_b])) / max(palm_size, 1e-6)


def _is_finger_extended(pts: np.ndarray, mcp: int, pip: int, tip: int, palm_size: float) -> bool:
    tip_wrist = _norm_dist(pts, tip, WRIST_IDX, palm_size)
    pip_wrist = _norm_dist(pts, pip, WRIST_IDX, palm_size)
    tip_mcp = _norm_dist(pts, tip, mcp, palm_size)
    return tip_wrist > pip_wrist * 1.10 and tip_wrist > 1.40 and tip_mcp > 0.60


def _is_finger_curled(pts: np.ndarray, mcp: int, pip: int, tip: int, palm_size: float) -> bool:
    tip_wrist = _norm_dist(pts, tip, WRIST_IDX, palm_size)
    pip_wrist = _norm_dist(pts, pip, WRIST_IDX, palm_size)
    tip_mcp = _norm_dist(pts, tip, mcp, palm_size)
    return tip_wrist < 1.30 or (tip_wrist <= pip_wrist * 1.05 and tip_mcp < 0.60)


def _is_thumb_extended(pts: np.ndarray, palm_size: float) -> bool:
    thumb_to_pinky_mcp = _norm_dist(pts, THUMB_TIP_IDX, PINKY_MCP_IDX, palm_size)
    thumb_to_index_mcp = _norm_dist(pts, THUMB_TIP_IDX, INDEX_MCP_IDX, palm_size)
    return thumb_to_pinky_mcp > 0.90 or thumb_to_index_mcp > 0.55


def _is_index_pointing(
    pts: np.ndarray,
    palm_size: float,
    extended: dict[str, bool],
    curled: dict[str, bool],
    tolerant: bool = False,
) -> bool:
    """Detect pointing robustly; even more tolerant while circle tracking is active."""
    if tolerant:
        # Reject only if multiple non-index fingers are clearly extended together
        if sum((extended["middle"], extended["ring"], extended["pinky"])) >= 2:
            return False
    elif extended["middle"] or extended["ring"] or extended["pinky"]:
        return False

    idx_tip_wrist = _norm_dist(pts, INDEX_TIP_IDX, WRIST_IDX, palm_size)
    idx_pip_wrist = _norm_dist(pts, INDEX_PIP_IDX, WRIST_IDX, palm_size)
    idx_tip_mcp = _norm_dist(pts, INDEX_TIP_IDX, INDEX_MCP_IDX, palm_size)

    other_tips = max(
        _norm_dist(pts, MIDDLE_TIP_IDX, WRIST_IDX, palm_size),
        _norm_dist(pts, RING_TIP_IDX, WRIST_IDX, palm_size),
        _norm_dist(pts, PINKY_TIP_IDX, WRIST_IDX, palm_size),
    )

    if extended["index"] and curled["middle"] and curled["ring"] and curled["pinky"]:
        return True

    if tolerant:
        others_folded = other_tips < 1.62 and idx_tip_wrist > other_tips * 1.08
        index_projected = idx_tip_wrist > 1.08 and idx_tip_wrist > idx_pip_wrist * 1.02 and idx_tip_mcp > 0.35
        return others_folded and index_projected

    others_folded = other_tips < 1.45 and idx_tip_wrist > other_tips * 1.15
    index_projected = idx_tip_wrist > 1.18 and idx_tip_wrist > idx_pip_wrist * 1.04 and idx_tip_mcp > 0.42
    return others_folded and index_projected


def classify_gesture(
    keypoints: np.ndarray,
    palm_size: Optional[float] = None,
    pinch_threshold: float = 0.42,
    circle_tracking_active: bool = False,
) -> tuple[GestureType, float]:
    """Classify a single frame's 21 keypoints using palm-size-normalized distances."""
    pts = np.asarray(keypoints, dtype=np.float32)
    if pts.shape != (21, 2):
        raise ValueError(f"Expected keypoints shape (21, 2), got {pts.shape}")

    ps = compute_palm_size(pts) if palm_size is None else float(palm_size)
    if ps < 1e-3:
        return GestureType.NONE, 0.0

    pinch_dist = _norm_dist(pts, THUMB_TIP_IDX, INDEX_TIP_IDX, ps)

    extended = {
        name: _is_finger_extended(pts, mcp, pip, tip, ps)
        for name, (mcp, pip, tip) in FINGER_SPECS.items()
    }
    curled = {
        name: _is_finger_curled(pts, mcp, pip, tip, ps)
        for name, (mcp, pip, tip) in FINGER_SPECS.items()
    }
    thumb_open = _is_thumb_extended(pts, ps)

    # 1. Pinch: while actively drawing a circle, require tighter pinch so perspective
    # overlap during circular motion doesn't hijack POINT prematurely.
    effective_pinch_thresh = pinch_threshold * (0.78 if circle_tracking_active else 1.0)
    index_tip_wrist = _norm_dist(pts, INDEX_TIP_IDX, WRIST_IDX, ps)
    other_extended = extended["middle"] or extended["ring"] or extended["pinky"]
    if pinch_dist < effective_pinch_thresh and (other_extended or index_tip_wrist >= 1.15):
        return GestureType.PINCH, pinch_dist

    # 2. Open palm: all 4 fingers extended and thumb open
    if all(extended.values()) and thumb_open:
        return GestureType.OPEN_PALM, pinch_dist

    # 3. Point: index extended while middle, ring, and pinky are folded
    if _is_index_pointing(pts, ps, extended, curled, tolerant=circle_tracking_active):
        return GestureType.POINT, pinch_dist

    # 4. Fist: all 4 main fingers curled
    if all(curled.values()):
        return GestureType.FIST, pinch_dist

    return GestureType.NONE, pinch_dist


def _fit_circle_kasa(points: np.ndarray) -> Optional[tuple[float, float, float]]:
    """Least-squares Kasa circle fit returning (cx, cy, radius) or None if degenerate."""
    if len(points) < 3:
        return None
    mx, my = float(points[:, 0].mean()), float(points[:, 1].mean())
    u = points[:, 0] - mx
    v = points[:, 1] - my

    design = np.column_stack((u, v, np.ones(len(points), dtype=np.float64)))
    rhs = -(u * u + v * v)
    coeffs, _, rank, _ = np.linalg.lstsq(design, rhs, rcond=None)
    if rank < 3:
        return None

    a, b, c = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    cx = mx - 0.5 * a
    cy = my - 0.5 * b
    r_sq = 0.25 * (a * a + b * b) - c
    if r_sq <= 1e-6 or not math.isfinite(r_sq):
        return None
    return cx, cy, math.sqrt(r_sq)


class CircleDetector:
    """Tracks an index fingertip trajectory in time and detects completed circles."""

    def __init__(self, config: Optional[CircleConfig] = None) -> None:
        self.config = config or CircleConfig()
        self._samples: deque[tuple[float, float, float, float]] = deque(
            maxlen=self.config.max_trajectory_points
        )
        self._cooldown_until: float = -1.0
        self._grace_start_ts: Optional[float] = None
        self._grace_reason: Optional[str] = None
        self._last_reset_reason: Optional[str] = None
        self._last_progress: CircleProgress = CircleProgress()

    def set_config(self, config: CircleConfig) -> None:
        """Update circle thresholds while keeping valid buffered samples."""
        old_max = self.config.max_trajectory_points
        self.config = config
        if config.max_trajectory_points != old_max:
            self._samples = deque(self._samples, maxlen=config.max_trajectory_points)

    @property
    def has_active_trail(self) -> bool:
        """True if at least 2 points are currently buffered in the circle trail."""
        return len(self._samples) >= 2

    def reset(self, reason: Optional[str] = None) -> None:
        """Clear recorded fingertip trajectory (preserving cooldown if active)."""
        if len(self._samples) >= 3 and reason:
            self._last_reset_reason = reason
        self._samples.clear()
        self._grace_start_ts = None
        self._grace_reason = None

    def clear_all(self) -> None:
        """Reset trajectory, grace period, and cooldown completely."""
        self._samples.clear()
        self._cooldown_until = -1.0
        self._grace_start_ts = None
        self._grace_reason = None
        self._last_reset_reason = None
        self._last_progress = CircleProgress()

    @property
    def trajectory(self) -> tuple[tuple[float, float], ...]:
        """Current buffered (x, y) trajectory points."""
        return tuple((x, y) for x, y, _, _ in self._samples)

    @property
    def progress_info(self) -> CircleProgress:
        """Latest live circle progress diagnostics."""
        return self._last_progress

    def _prune_old_samples(self, now: float) -> None:
        cutoff = now - self.config.trajectory_window_sec
        had_samples = len(self._samples) > 0
        while self._samples and self._samples[0][3] < cutoff:
            self._samples.popleft()
        if had_samples and not self._samples:
            self._last_reset_reason = "Circle timed out - draw within 2-3s"
            self._grace_start_ts = None
            self._grace_reason = None

    def _inspect_segment(
        self,
        seg: np.ndarray,
        mean_palm_size: float,
    ) -> tuple[Optional[CircleMatch], float, Optional[tuple[float, float, float]], Optional[str]]:
        """Evaluate segment, returning (match, progress_0_to_1, preview_circle, hint)."""
        cfg = self.config
        if len(seg) < 4 or mean_palm_size <= 1e-3:
            return None, 0.0, None, None

        diffs = np.diff(seg, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        arc_len = float(seg_lens.sum())
        arc_len_norm = arc_len / mean_palm_size
        if arc_len_norm < 0.35:
            return None, 0.05, None, None

        if len(diffs) >= 2:
            dots = np.sum(diffs[:-1] * diffs[1:], axis=1)
            smooth_ratio = float(np.mean(dots > 0.0))
            if smooth_ratio < cfg.min_smooth_step_ratio:
                return None, 0.08, None, "Move smoothly in a curve"
            cross = diffs[:-1, 0] * diffs[1:, 1] - diffs[:-1, 1] * diffs[1:, 0]
            turns = np.arctan2(cross, dots)
            if float(np.max(np.abs(turns))) > 2.10:
                return None, 0.08, None, "Avoid sharp reversals"
            turn_consistency = abs(float(turns.sum())) / max(float(np.abs(turns).sum()), 1e-6)
            if turn_consistency < cfg.min_turn_consistency:
                return None, 0.08, None, "Keep curving one direction"

        fit = _fit_circle_kasa(seg)
        if fit is None:
            return None, 0.05, None, "Straight line - curve your path"
        cx, cy, radius = fit

        radius_norm = radius / mean_palm_size
        if radius_norm > cfg.max_radius_norm:
            return None, 0.05, None, "Too straight - curve into a circle"
        if radius_norm < cfg.min_radius_norm:
            return None, 0.1, (cx, cy, radius), "Circle too small - draw wider"

        radial_dists = np.hypot(seg[:, 0] - cx, seg[:, 1] - cy)
        rmse = float(np.sqrt(np.mean((radial_dists - radius) ** 2)))
        circularity = max(0.0, 1.0 - rmse / max(radius, 1e-6))

        angles = np.arctan2(seg[:, 1] - cy, seg[:, 0] - cx)
        dtheta = (np.diff(angles) + math.pi) % (2.0 * math.pi) - math.pi
        if float(np.max(np.abs(dtheta))) > 1.85:
            return None, 0.08, (cx, cy, radius), "Move steadily around circle"
        net_sweep = float(np.sum(dtheta))
        abs_sweep = abs(net_sweep)
        total_abs_dtheta = float(np.sum(np.abs(dtheta)))
        winding_ratio = abs_sweep / max(total_abs_dtheta, 1e-6)

        if winding_ratio < cfg.min_winding_ratio:
            return None, 0.1, (cx, cy, radius), "Keep moving in one direction"

        progress = max(0.0, min(0.99, abs_sweep / max(cfg.completion_angle_rad, 1e-6)))
        preview = (cx, cy, radius)

        if len(seg) < cfg.min_trajectory_points:
            return None, progress, preview, None
        if arc_len_norm < cfg.min_arc_length_norm:
            return None, progress, preview, None
        if circularity < cfg.circularity_threshold:
            return None, progress * 0.75, preview, "Keep path rounder"
        if abs_sweep < cfg.completion_angle_rad:
            return None, progress, preview, None

        expected_arc = abs_sweep * radius
        if arc_len / max(expected_arc, 1e-6) > cfg.max_excess_arc_ratio:
            return None, progress * 0.7, preview, "Keep path smooth"

        closure_dist = float(math.hypot(seg[-1, 0] - seg[0, 0], seg[-1, 1] - seg[0, 1]))
        if closure_dist / max(radius, 1e-6) > cfg.max_closure_ratio:
            return None, 0.85, preview, "Close the loop"

        dx = seg[:, 0] - cx
        dy = seg[:, 1] - cy
        quadrants = set(zip((dx >= 0.0).tolist(), (dy >= 0.0).tolist()))
        if len(quadrants) < 3:
            return None, progress, preview, None

        return (
            CircleMatch(
                center=(cx, cy),
                radius=radius,
                circularity=circularity,
                sweep_rad=abs_sweep,
            ),
            1.0,
            preview,
            None,
        )

    def _evaluate_segment(
        self,
        seg: np.ndarray,
        mean_palm_size: float,
    ) -> Optional[CircleMatch]:
        """Check whether a trajectory segment forms a completed, palm-normalized circle."""
        match, _, _, _ = self._inspect_segment(seg, mean_palm_size)
        return match

    def update(
        self,
        point: tuple[float, float],
        palm_size: float,
        is_pointing: bool = True,
        reset_immediately: bool = False,
        reset_reason: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> Optional[CircleMatch]:
        """Record fingertip sample with timestamp and return CircleMatch on completion."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        self._prune_old_samples(now)

        if self._cooldown_until > 0.0 and now < self._cooldown_until:
            if reset_immediately or not is_pointing:
                self._samples.clear()
                self._grace_start_ts = None
                self._grace_reason = None
            self._last_progress = CircleProgress(
                progress=0.0,
                preview_circle=None,
                status_text="PORTAL OPENED",
                reset_reason=None,
                point_count=0,
            )
            return None

        if reset_immediately:
            self.reset(reason=reset_reason or "Gesture switched")
            self._last_progress = CircleProgress(
                status_text="DRAW A CIRCLE",
                reset_reason=self._last_reset_reason,
                point_count=0,
            )
            return None

        if not is_pointing or palm_size <= 1e-3:
            if self._samples:
                if self._grace_start_ts is None:
                    self._grace_start_ts = now
                    self._grace_reason = reset_reason or "Lost pointing gesture"
                elif now - self._grace_start_ts > self.config.gesture_grace_sec:
                    self.reset(reason=self._grace_reason or reset_reason or "Lost pointing gesture")
            self._last_progress = CircleProgress(
                progress=self._last_progress.progress if self._samples else 0.0,
                preview_circle=self._last_progress.preview_circle if self._samples else None,
                status_text="HOLD POINT TO CONTINUE" if self._samples else "DRAW A CIRCLE",
                reset_reason=self._last_reset_reason,
                point_count=len(self._samples),
            )
            return None

        # Valid pointing frame recovered within grace period
        self._grace_start_ts = None
        self._grace_reason = None
        self._last_reset_reason = None

        px, py = float(point[0]), float(point[1])
        should_append = True
        if self._samples:
            lx, ly, _, _ = self._samples[-1]
            step_norm = math.hypot(px - lx, py - ly) / palm_size
            if step_norm < self.config.min_step_norm:
                should_append = False

        if should_append:
            self._samples.append((px, py, float(palm_size), now))

        n = len(self._samples)
        if n < 4:
            self._last_progress = CircleProgress(
                progress=0.05 * n,
                preview_circle=None,
                status_text="DRAW A CIRCLE",
                reset_reason=None,
                point_count=n,
            )
            return None

        pts = np.array([(s[0], s[1]) for s in self._samples], dtype=np.float64)
        palms = np.array([s[2] for s in self._samples], dtype=np.float64)

        best_progress = 0.0
        best_preview: Optional[tuple[float, float, float]] = None
        best_hint: Optional[str] = None

        # Evaluate recent suffixes first so leading pre-circle motion does not pollute fit
        min_eval = min(n, self.config.min_trajectory_points)
        for start_idx in range(n - min_eval, -1, -1):
            mean_ps = float(palms[start_idx:].mean())
            match, prog, preview, hint = self._inspect_segment(pts[start_idx:], mean_ps)
            if match is not None:
                self._samples.clear()
                self._grace_start_ts = None
                self._grace_reason = None
                self._cooldown_until = now + self.config.cooldown_sec
                self._last_progress = CircleProgress(
                    progress=1.0,
                    preview_circle=(match.center[0], match.center[1], match.radius),
                    status_text="CIRCLE DETECTED",
                    reset_reason=None,
                    point_count=0,
                    swept_angle_deg=360.0,
                )
                return match
            if prog >= best_progress:
                best_progress = prog
                if preview is not None:
                    best_preview = preview
                best_hint = hint

        status = "KEEP GOING" if best_progress >= 0.2 else (best_hint or "DRAW A CIRCLE")
        swept_deg = best_progress * math.degrees(self.config.completion_angle_rad) if best_preview is not None else 0.0
        self._last_progress = CircleProgress(
            progress=best_progress,
            preview_circle=best_preview,
            status_text=status,
            reset_reason=None,
            point_count=n,
            swept_angle_deg=swept_deg,
        )
        return None


@dataclass
class _HandSpellState:
    """Per-hand spell tracking state for time-based debounce and score smoothing."""
    candidate: MysticSpell = MysticSpell.NONE
    candidate_since: float = 0.0
    candidate_frames: int = 0
    confirmed: MysticSpell = MysticSpell.NONE
    ema_scores: dict[MysticSpell, float] = field(default_factory=dict)


@dataclass
class _DebounceTrack:
    candidate: GestureType = GestureType.NONE
    candidate_since: float = 0.0
    candidate_frames: int = 0
    confirmed: GestureType = GestureType.NONE
    missing_frames: int = 0
    last_palm_center: tuple[float, float] = (0.0, 0.0)
    last_palm_size: float = 1.0
    last_pinch_point: tuple[float, float] = (0.0, 0.0)
    last_index_tip: tuple[float, float] = (0.0, 0.0)
    last_handedness: Optional[str] = None
    circle_detector: CircleDetector = field(default_factory=CircleDetector)
    spell_state: _HandSpellState = field(default_factory=_HandSpellState)


class GestureRecognizer:
    """Debounced multi-hand gesture recognizer generating discrete + hold events."""

    def __init__(
        self,
        debounce_frames: int = 4,  # Kept for backward compatibility; time-based debounce is used
        pinch_threshold: float = 0.42,
        missing_reset_frames: int = 5,
        circle_config: Optional[CircleConfig] = None,
        pose_classifier: Optional[MysticPoseClassifier] = None,
        debounce_time_sec: float = DEBOUNCE_TIME_SEC,
        entry_time_sec: Optional[float] = None,
        exit_time_sec: float = EXIT_DEBOUNCE_TIME_SEC,
        maintain_confidence_factor: float = 0.72,
        score_ema_alpha: float = 0.50,
    ) -> None:
        if not 3 <= debounce_frames <= 5:
            raise ValueError(f"debounce_frames should be between 3 and 5, got {debounce_frames}")
        self.debounce_frames = debounce_frames
        self.entry_time_sec = float(debounce_time_sec if entry_time_sec is None else entry_time_sec)
        self.debounce_time_sec = self.entry_time_sec
        self.exit_time_sec = float(exit_time_sec)
        self.maintain_confidence_factor = float(maintain_confidence_factor)
        self.score_ema_alpha = score_ema_alpha
        self.pinch_threshold = pinch_threshold
        self.missing_reset_frames = missing_reset_frames
        self.circle_config = circle_config or CircleConfig()
        self.pose_classifier = pose_classifier or MysticPoseClassifier()
        self._tracks: dict[int, _DebounceTrack] = {}
        self.last_spell_events: list[GestureEvent] = []

    @property
    def active_spell(self) -> MysticSpell:
        # Return the highest-confidence confirmed spell across all hands
        best_spell = MysticSpell.NONE
        best_conf = 0.0
        for track in self._tracks.values():
            if track.spell_state.confirmed != MysticSpell.NONE:
                conf = track.spell_state.ema_scores.get(track.spell_state.confirmed, 0.0)
                if conf > best_conf:
                    best_conf = conf
                    best_spell = track.spell_state.confirmed
        return best_spell

    @property
    def active_spell_name(self) -> str:
        return SPELL_DISPLAY_NAMES.get(self.active_spell, self.active_spell.value)

    @property
    def active_spell_confidence(self) -> float:
        best_conf = 0.0
        for track in self._tracks.values():
            if track.spell_state.confirmed != MysticSpell.NONE:
                conf = track.spell_state.ema_scores.get(track.spell_state.confirmed, 0.0)
                if conf > best_conf:
                    best_conf = conf
        return best_conf

    @property
    def spell_scores(self) -> dict[MysticSpell, float]:
        # Merge EMA-smoothed scores across all hands (max pooling)
        merged: dict[MysticSpell, float] = {sp: 0.0 for sp in SIX_SPELLS}
        for track in self._tracks.values():
            for sp, score in track.spell_state.ema_scores.items():
                if score > merged.get(sp, 0.0):
                    merged[sp] = score
        return merged

    def set_circle_config(self, config: CircleConfig) -> None:
        """Update circle detection thresholds for all active and future tracks."""
        self.circle_config = config
        for track in self._tracks.values():
            track.circle_detector.set_config(config)

    def reset(self) -> None:
        """Clear all debouncing, spell state, and circle trajectory history."""
        self._tracks.clear()
        self.last_spell_events = []

    def _transition_events(
        self,
        hand_id: int,
        prev_confirmed: GestureType,
        new_confirmed: GestureType,
        palm_center: tuple[float, float],
        palm_size: float,
        pinch_point: tuple[float, float],
        index_tip: tuple[float, float],
    ) -> list[GestureEvent]:
        events: list[GestureEvent] = []

        # End events when leaving active continuous gestures
        if prev_confirmed == GestureType.PINCH and new_confirmed != GestureType.PINCH:
            events.append(
                GestureEvent(
                    hand_id=hand_id,
                    event_type=GestureEventType.PINCH_END,
                    gesture=new_confirmed,
                    palm_center=palm_center,
                    palm_size=palm_size,
                    pinch_point=pinch_point,
                    index_tip=index_tip,
                )
            )
        if prev_confirmed == GestureType.POINT and new_confirmed != GestureType.POINT:
            events.append(
                GestureEvent(
                    hand_id=hand_id,
                    event_type=GestureEventType.POINT_END,
                    gesture=new_confirmed,
                    palm_center=palm_center,
                    palm_size=palm_size,
                    pinch_point=pinch_point,
                    index_tip=index_tip,
                )
            )

        # Start / hold events for current confirmed gesture
        if new_confirmed == GestureType.OPEN_PALM and prev_confirmed != GestureType.OPEN_PALM:
            events.append(
                GestureEvent(
                    hand_id=hand_id,
                    event_type=GestureEventType.PALM_OPEN,
                    gesture=new_confirmed,
                    palm_center=palm_center,
                    palm_size=palm_size,
                    pinch_point=pinch_point,
                    index_tip=index_tip,
                )
            )
        elif new_confirmed == GestureType.FIST and prev_confirmed != GestureType.FIST:
            events.append(
                GestureEvent(
                    hand_id=hand_id,
                    event_type=GestureEventType.FIST,
                    gesture=new_confirmed,
                    palm_center=palm_center,
                    palm_size=palm_size,
                    pinch_point=pinch_point,
                    index_tip=index_tip,
                )
            )
        elif new_confirmed == GestureType.PINCH:
            ev_type = (
                GestureEventType.PINCH_HOLD
                if prev_confirmed == GestureType.PINCH
                else GestureEventType.PINCH_START
            )
            events.append(
                GestureEvent(
                    hand_id=hand_id,
                    event_type=ev_type,
                    gesture=new_confirmed,
                    palm_center=palm_center,
                    palm_size=palm_size,
                    pinch_point=pinch_point,
                    index_tip=index_tip,
                )
            )
        elif new_confirmed == GestureType.POINT and prev_confirmed != GestureType.POINT:
            events.append(
                GestureEvent(
                    hand_id=hand_id,
                    event_type=GestureEventType.POINT_START,
                    gesture=new_confirmed,
                    palm_center=palm_center,
                    palm_size=palm_size,
                    pinch_point=pinch_point,
                    index_tip=index_tip,
                )
            )

        return events

    def _select_smoothed_spell(
        self,
        raw_spell: MysticSpell,
        spell_state: _HandSpellState,
    ) -> MysticSpell:
        """Select candidate spell from EMA-smoothed scores with hysteresis."""
        if raw_spell == MysticSpell.FIST:
            return MysticSpell.FIST
        if raw_spell == MysticSpell.MIRROR_DIMENSION:
            return MysticSpell.MIRROR_DIMENSION

        min_conf = self.pose_classifier.min_confidence
        min_margin = self.pose_classifier.min_margin
        maintain_thresh = min_conf * self.maintain_confidence_factor

        ranked = sorted(spell_state.ema_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_spell, top_score = ranked[0] if ranked else (MysticSpell.NONE, 0.0)
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0

        # Lower threshold to maintain an already confirmed active spell
        if spell_state.confirmed not in (MysticSpell.NONE, MysticSpell.FIST):
            cur_score = spell_state.ema_scores.get(spell_state.confirmed, 0.0)
            if cur_score >= maintain_thresh:
                if top_spell != spell_state.confirmed and top_score >= min_conf and (top_score - cur_score) >= min_margin:
                    return top_spell
                return spell_state.confirmed

        if top_score < min_conf:
            return MysticSpell.NONE
        if (top_score - second_score) < min_margin and second_score >= min_conf:
            return MysticSpell.NONE
        return top_spell

    def _update_spell_state(
        self,
        track: _DebounceTrack,
        raw_spell: MysticSpell,
        scores: dict[MysticSpell, float],
        now: float,
        explicit_timestamp: bool = True,
    ) -> list[GestureEvent]:
        """Update per-hand spell state with asymmetric time-based debounce and smoothed-score selection."""
        events: list[GestureEvent] = []
        spell_state = track.spell_state

        # EMA smooth the raw scores (initialize at 0.0 so single-frame spikes are damped)
        for sp in SIX_SPELLS:
            raw = scores.get(sp, 0.0)
            prev_ema = spell_state.ema_scores.get(sp, 0.0)
            spell_state.ema_scores[sp] = self.score_ema_alpha * raw + (1.0 - self.score_ema_alpha) * prev_ema

        # FIST is immediate (does not emit a spell SPELL_START; GestureEventType.FIST handles effects)
        if raw_spell == MysticSpell.FIST:
            if spell_state.confirmed != MysticSpell.FIST:
                if spell_state.confirmed not in (MysticSpell.NONE, MysticSpell.FIST):
                    events.append(
                        GestureEvent(
                            hand_id=0,
                            event_type=GestureEventType.SPELL_END,
                            gesture=GestureType.NONE,
                            palm_center=track.last_palm_center,
                            palm_size=track.last_palm_size,
                            pinch_point=track.last_pinch_point,
                            index_tip=track.last_index_tip,
                            spell=spell_state.confirmed,
                        )
                    )
                spell_state.confirmed = MysticSpell.FIST
            spell_state.candidate = MysticSpell.FIST
            spell_state.candidate_since = now
            spell_state.candidate_frames = 1
            return events

        selected_spell = self._select_smoothed_spell(raw_spell, spell_state)

        # Asymmetric debounce: faster entry (~100ms), slower exit (~250ms)
        if selected_spell == spell_state.candidate:
            spell_state.candidate_frames += 1
            is_exit = (
                spell_state.confirmed not in (MysticSpell.NONE, MysticSpell.FIST)
                and selected_spell == MysticSpell.NONE
            )
            req_time = self.exit_time_sec if is_exit else self.entry_time_sec
            time_ok = (now - spell_state.candidate_since) >= req_time
            frames_ok = (not explicit_timestamp) and (spell_state.candidate_frames >= self.debounce_frames)
            if time_ok or frames_ok:
                if selected_spell != spell_state.confirmed:
                    if spell_state.confirmed not in (MysticSpell.NONE, MysticSpell.FIST):
                        events.append(
                            GestureEvent(
                                hand_id=0,
                                event_type=GestureEventType.SPELL_END,
                                gesture=GestureType.NONE,
                                palm_center=track.last_palm_center,
                                palm_size=track.last_palm_size,
                                pinch_point=track.last_pinch_point,
                                index_tip=track.last_index_tip,
                                spell=spell_state.confirmed,
                            )
                        )
                    if selected_spell not in (MysticSpell.NONE, MysticSpell.FIST):
                        events.append(
                            GestureEvent(
                                hand_id=0,
                                event_type=GestureEventType.SPELL_START,
                                gesture=GestureType.NONE,
                                palm_center=track.last_palm_center,
                                palm_size=track.last_palm_size,
                                pinch_point=track.last_pinch_point,
                                index_tip=track.last_index_tip,
                                spell=selected_spell,
                            )
                        )
                    spell_state.confirmed = selected_spell
        else:
            spell_state.candidate = selected_spell
            spell_state.candidate_since = now
            spell_state.candidate_frames = 1

        return events

    def update(
        self,
        detections: Iterable[HandDetection],
        timestamp: Optional[float] = None,
    ) -> tuple[list[HandGestureState], list[GestureEvent]]:
        """Process current frame's HandDetections and return per-hand states + all events."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        det_list = list(detections)
        seen_ids = {det.hand_id for det in det_list}
        all_events: list[GestureEvent] = []
        states: list[HandGestureState] = []

        # Handle missing hands cleanly while allowing brief tracking gaps
        expired_ids: list[int] = []
        for hand_id, track in self._tracks.items():
            if hand_id in seen_ids:
                continue
            track.missing_frames += 1
            track.circle_detector.update(
                point=track.last_index_tip,
                palm_size=track.last_palm_size,
                is_pointing=False,
                reset_immediately=False,
                reset_reason="Hand detection lost briefly",
                timestamp=now,
            )
            if track.missing_frames >= self.missing_reset_frames:
                end_events = self._transition_events(
                    hand_id=hand_id,
                    prev_confirmed=track.confirmed,
                    new_confirmed=GestureType.NONE,
                    palm_center=track.last_palm_center,
                    palm_size=track.last_palm_size,
                    pinch_point=track.last_pinch_point,
                    index_tip=track.last_index_tip,
                )
                all_events.extend(end_events)
                # Also end any active spell
                if track.spell_state.confirmed not in (MysticSpell.NONE, MysticSpell.FIST):
                    all_events.append(
                        GestureEvent(
                            hand_id=hand_id,
                            event_type=GestureEventType.SPELL_END,
                            gesture=GestureType.NONE,
                            palm_center=track.last_palm_center,
                            palm_size=track.last_palm_size,
                            pinch_point=track.last_pinch_point,
                            index_tip=track.last_index_tip,
                            spell=track.spell_state.confirmed,
                        )
                    )
                expired_ids.append(hand_id)

        for hand_id in expired_ids:
            del self._tracks[hand_id]

        # Classify the 6 Mystic Gestures & Seals across all detected hands (supports 2-hand Mirror Dimension)
        circle_hand_id = next(
            (hid for hid, tr in self._tracks.items() if tr.circle_detector.has_active_trail),
            None,
        )
        frame_pose, per_hand_pose = self.pose_classifier.classify_frame(
            det_list,
            circle_tracking_hand_id=circle_hand_id,
        )

        # Sort detections by confidence for stable hand assignment
        det_list.sort(key=lambda d: d.confidence, reverse=True)

        for det in det_list:
            pts = np.asarray(det.keypoints, dtype=np.float32)
            palm_size = det.palm_size if det.palm_size > 0 else compute_palm_size(pts)
            palm_center = det.palm_center if det.palm_center else compute_palm_center(pts)
            pinch_pt = (
                float((pts[THUMB_TIP_IDX, 0] + pts[INDEX_TIP_IDX, 0]) * 0.5),
                float((pts[THUMB_TIP_IDX, 1] + pts[INDEX_TIP_IDX, 1]) * 0.5),
            )
            index_tip = (float(pts[INDEX_TIP_IDX, 0]), float(pts[INDEX_TIP_IDX, 1]))

            # Try to match by handedness first for stable identity
            track = self._tracks.get(det.hand_id)
            if track is None:
                # Try to find a track with matching handedness
                matched_handedness = det.handedness
                if matched_handedness:
                    for tid, t in self._tracks.items():
                        if tid not in seen_ids and t.last_handedness == matched_handedness:
                            track = t
                            # Reassign hand_id to maintain identity
                            track = self._tracks.pop(tid)
                            self._tracks[det.hand_id] = track
                            break

                if track is None:
                    track = _DebounceTrack(
                        circle_detector=CircleDetector(config=self.circle_config)
                    )
                    self._tracks[det.hand_id] = track

            track.last_handedness = det.handedness

            circle_tracking_active = (
                track.circle_detector.has_active_trail
                or track.confirmed == GestureType.POINT
            )
            raw_gesture, norm_pinch = classify_gesture(
                pts,
                palm_size=palm_size,
                pinch_threshold=self.pinch_threshold,
                circle_tracking_active=circle_tracking_active,
            )

            track.missing_frames = 0
            track.last_palm_center = palm_center
            track.last_palm_size = palm_size
            track.last_pinch_point = pinch_pt
            track.last_index_tip = index_tip

            # Asymmetric time-based gesture debounce (with frame fallback when timestamp is omitted)
            prev_confirmed = track.confirmed
            explicit_ts = timestamp is not None
            if raw_gesture == track.candidate:
                track.candidate_frames += 1
                is_exit = prev_confirmed != GestureType.NONE and raw_gesture == GestureType.NONE
                req_time = self.exit_time_sec if is_exit else self.entry_time_sec
                time_ok = (now - track.candidate_since) >= req_time
                frames_ok = (not explicit_ts) and (track.candidate_frames >= self.debounce_frames)
                if time_ok or frames_ok:
                    if raw_gesture != track.confirmed:
                        track.confirmed = raw_gesture
            else:
                track.candidate = raw_gesture
                track.candidate_since = now
                track.candidate_frames = 1

            new_confirmed = track.confirmed

            events = self._transition_events(
                hand_id=det.hand_id,
                prev_confirmed=prev_confirmed,
                new_confirmed=new_confirmed,
                palm_center=palm_center,
                palm_size=palm_size,
                pinch_point=pinch_pt,
                index_tip=index_tip,
            )

            # Record while POINT or SLING_RING is active/entering; give NONE and brief PINCH
            # a grace period instead of wiping the trail immediately.
            hand_pose = per_hand_pose.get(det.hand_id)
            hand_raw_spell = hand_pose.spell if hand_pose else MysticSpell.NONE
            is_pointing = raw_gesture == GestureType.POINT or hand_raw_spell == MysticSpell.SLING_RING
            deliberate_other = new_confirmed in (
                GestureType.OPEN_PALM,
                GestureType.FIST,
            ) or track.spell_state.confirmed in (
                MysticSpell.WARD_SEAL,
                MysticSpell.ELDRITCH_SHIELD,
                MysticSpell.MIRROR_DIMENSION,
                MysticSpell.ASTRAL_PROJECTION,
                MysticSpell.MYSTICAL_CHANNELING,
                MysticSpell.FIST,
            )
            if new_confirmed in (GestureType.OPEN_PALM, GestureType.FIST):
                reset_reason = f"Switched to {new_confirmed.value}"
            elif deliberate_other and track.spell_state.confirmed != MysticSpell.NONE:
                reset_reason = f"Switched to {track.spell_state.confirmed.value}"
            else:
                reset_reason = "Lost pointing gesture"
            circle_match = track.circle_detector.update(
                point=index_tip,
                palm_size=palm_size,
                is_pointing=is_pointing,
                reset_immediately=deliberate_other,
                reset_reason=reset_reason,
                timestamp=now,
            )
            if circle_match is not None:
                events.append(
                    GestureEvent(
                        hand_id=det.hand_id,
                        event_type=GestureEventType.CIRCLE_COMPLETE,
                        gesture=new_confirmed,
                        palm_center=palm_center,
                        palm_size=palm_size,
                        pinch_point=pinch_pt,
                        index_tip=index_tip,
                        circle_center=circle_match.center,
                        circle_radius=circle_match.radius,
                        spell=MysticSpell.SLING_RING,
                    )
                )

            # Update per-hand spell state using per-hand pose classification + frame-level two-hand Mirror Dimension
            hand_pose = per_hand_pose.get(det.hand_id)
            hand_spell = hand_pose.spell if hand_pose else MysticSpell.NONE
            hand_scores = dict(hand_pose.scores) if hand_pose else {sp: 0.0 for sp in SIX_SPELLS}
            if frame_pose.spell == MysticSpell.MIRROR_DIMENSION and len(det_list) >= 2:
                hand_spell = MysticSpell.MIRROR_DIMENSION
                hand_scores[MysticSpell.MIRROR_DIMENSION] = max(
                    hand_scores.get(MysticSpell.MIRROR_DIMENSION, 0.0),
                    frame_pose.confidence,
                )
            spell_events = self._update_spell_state(
                track, hand_spell, hand_scores, now, explicit_timestamp=(timestamp is not None)
            )
            # Fix hand_id in spell events
            for ev in spell_events:
                ev.hand_id = det.hand_id
            all_events.extend(events)
            all_events.extend(spell_events)
            prog = track.circle_detector.progress_info

            states.append(
                HandGestureState(
                    hand_id=det.hand_id,
                    raw_gesture=raw_gesture,
                    confirmed_gesture=new_confirmed,
                    events=events,
                    palm_center=palm_center,
                    palm_size=palm_size,
                    pinch_point=pinch_pt,
                    index_tip=index_tip,
                    wrist_point=(float(pts[WRIST_IDX, 0]), float(pts[WRIST_IDX, 1])),
                    normalized_pinch_distance=norm_pinch,
                    circle_trajectory=track.circle_detector.trajectory,
                    circle_center=circle_match.center if circle_match else None,
                    circle_radius=circle_match.radius if circle_match else None,
                    circle_progress=prog.progress,
                    circle_preview=prog.preview_circle,
                    circle_status=prog.status_text,
                    circle_reset_reason=prog.reset_reason,
                    circle_swept_deg=prog.swept_angle_deg,
                    spell=track.spell_state.confirmed,
                    spell_confidence=track.spell_state.ema_scores.get(track.spell_state.confirmed, 0.0),
                    spell_scores=dict(track.spell_state.ema_scores),
                )
            )

        return states, all_events
