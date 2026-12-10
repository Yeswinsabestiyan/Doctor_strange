"""Gesture classification, circle trajectory detection, and debounced events."""

from __future__ import annotations

import math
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


@dataclass
class CircleConfig:
    """Configurable thresholds for palm-normalized fingertip circle detection."""

    min_trajectory_points: int = 14
    max_trajectory_points: int = 45
    max_point_age_frames: int = 60
    min_step_norm: float = 0.04
    min_radius_norm: float = 0.45
    max_radius_norm: float = 4.5
    min_arc_length_norm: float = 2.4
    circularity_threshold: float = 0.72
    completion_angle_rad: float = 1.65 * math.pi
    min_winding_ratio: float = 0.72
    max_closure_ratio: float = 1.55
    cooldown_frames: int = 12


@dataclass
class CircleMatch:
    """Detected completed circular trajectory result."""

    center: tuple[float, float]
    radius: float
    circularity: float
    sweep_rad: float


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
    normalized_pinch_distance: float = 0.0
    circle_trajectory: tuple[tuple[float, float], ...] = ()
    circle_center: Optional[tuple[float, float]] = None
    circle_radius: Optional[float] = None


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


def classify_gesture(
    keypoints: np.ndarray,
    palm_size: Optional[float] = None,
    pinch_threshold: float = 0.42,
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

    # 1. Pinch: thumb tip close to index tip, and not a tightly closed fist
    index_tip_wrist = _norm_dist(pts, INDEX_TIP_IDX, WRIST_IDX, ps)
    other_extended = extended["middle"] or extended["ring"] or extended["pinky"]
    if pinch_dist < pinch_threshold and (other_extended or index_tip_wrist >= 1.15):
        return GestureType.PINCH, pinch_dist

    # 2. Open palm: all 4 fingers extended and thumb open
    if all(extended.values()) and thumb_open:
        return GestureType.OPEN_PALM, pinch_dist

    # 3. Point: index extended while middle, ring, and pinky are curled
    if extended["index"] and curled["middle"] and curled["ring"] and curled["pinky"]:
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
    """Tracks an index fingertip trajectory and detects completed circular motions."""

    def __init__(self, config: Optional[CircleConfig] = None) -> None:
        self.config = config or CircleConfig()
        self._samples: deque[tuple[float, float, float, int]] = deque(
            maxlen=self.config.max_trajectory_points
        )
        self._frame_idx: int = 0
        self._cooldown_remaining: int = 0

    def reset(self) -> None:
        """Clear recorded fingertip trajectory (preserving cooldown if active)."""
        self._samples.clear()

    def clear_all(self) -> None:
        """Reset trajectory and cooldown completely."""
        self._samples.clear()
        self._cooldown_remaining = 0

    @property
    def trajectory(self) -> tuple[tuple[float, float], ...]:
        """Current buffered (x, y) trajectory points."""
        return tuple((x, y) for x, y, _, _ in self._samples)

    def _prune_old_samples(self) -> None:
        cutoff = self._frame_idx - self.config.max_point_age_frames
        while self._samples and self._samples[0][3] < cutoff:
            self._samples.popleft()

    def _evaluate_segment(
        self,
        seg: np.ndarray,
        mean_palm_size: float,
    ) -> Optional[CircleMatch]:
        """Check whether a trajectory segment forms a completed, palm-normalized circle."""
        cfg = self.config
        if len(seg) < cfg.min_trajectory_points or mean_palm_size <= 1e-3:
            return None

        diffs = np.diff(seg, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        arc_len_norm = float(seg_lens.sum()) / mean_palm_size
        if arc_len_norm < cfg.min_arc_length_norm:
            return None

        fit = _fit_circle_kasa(seg)
        if fit is None:
            return None
        cx, cy, radius = fit

        radius_norm = radius / mean_palm_size
        if radius_norm < cfg.min_radius_norm or radius_norm > cfg.max_radius_norm:
            return None

        radial_dists = np.hypot(seg[:, 0] - cx, seg[:, 1] - cy)
        rmse = float(np.sqrt(np.mean((radial_dists - radius) ** 2)))
        circularity = max(0.0, 1.0 - rmse / max(radius, 1e-6))
        if circularity < cfg.circularity_threshold:
            return None

        angles = np.arctan2(seg[:, 1] - cy, seg[:, 0] - cx)
        dtheta = (np.diff(angles) + math.pi) % (2.0 * math.pi) - math.pi
        net_sweep = float(np.sum(dtheta))
        abs_sweep = abs(net_sweep)
        if abs_sweep < cfg.completion_angle_rad:
            return None

        total_abs_dtheta = float(np.sum(np.abs(dtheta)))
        winding_ratio = abs_sweep / max(total_abs_dtheta, 1e-6)
        if winding_ratio < cfg.min_winding_ratio:
            return None

        closure_dist = float(math.hypot(seg[-1, 0] - seg[0, 0], seg[-1, 1] - seg[0, 1]))
        if closure_dist / max(radius, 1e-6) > cfg.max_closure_ratio:
            return None

        # Require points to visit at least 3 quadrants around the fitted center
        dx = seg[:, 0] - cx
        dy = seg[:, 1] - cy
        quadrants = set(zip((dx >= 0.0).tolist(), (dy >= 0.0).tolist()))
        if len(quadrants) < 3:
            return None

        return CircleMatch(
            center=(cx, cy),
            radius=radius,
            circularity=circularity,
            sweep_rad=abs_sweep,
        )

    def update(
        self,
        point: tuple[float, float],
        palm_size: float,
        is_pointing: bool = True,
    ) -> Optional[CircleMatch]:
        """Record a fingertip sample and return a CircleMatch once a circle completes."""
        self._frame_idx += 1
        self._prune_old_samples()

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            if not is_pointing:
                self._samples.clear()
            return None

        if not is_pointing or palm_size <= 1e-3:
            self._samples.clear()
            return None

        px, py = float(point[0]), float(point[1])
        if self._samples:
            lx, ly, _, _ = self._samples[-1]
            step_norm = math.hypot(px - lx, py - ly) / palm_size
            if step_norm < self.config.min_step_norm:
                return None

        self._samples.append((px, py, float(palm_size), self._frame_idx))

        n = len(self._samples)
        if n < self.config.min_trajectory_points:
            return None

        pts = np.array([(s[0], s[1]) for s in self._samples], dtype=np.float64)
        palms = np.array([s[2] for s in self._samples], dtype=np.float64)

        # Evaluate recent suffixes first so leading pre-circle motion does not pollute fit
        max_start = n - self.config.min_trajectory_points
        for start_idx in range(max_start, -1, -1):
            mean_ps = float(palms[start_idx:].mean())
            match = self._evaluate_segment(pts[start_idx:], mean_ps)
            if match is not None:
                self._samples.clear()
                self._cooldown_remaining = self.config.cooldown_frames
                return match

        return None


@dataclass
class _DebounceTrack:
    candidate: GestureType = GestureType.NONE
    candidate_count: int = 0
    confirmed: GestureType = GestureType.NONE
    missing_frames: int = 0
    last_palm_center: tuple[float, float] = (0.0, 0.0)
    last_palm_size: float = 1.0
    last_pinch_point: tuple[float, float] = (0.0, 0.0)
    last_index_tip: tuple[float, float] = (0.0, 0.0)
    circle_detector: CircleDetector = field(default_factory=CircleDetector)


class GestureRecognizer:
    """Debounced multi-hand gesture recognizer generating discrete + hold events."""

    def __init__(
        self,
        debounce_frames: int = 4,
        pinch_threshold: float = 0.42,
        missing_reset_frames: int = 4,
        circle_config: Optional[CircleConfig] = None,
    ) -> None:
        if not 3 <= debounce_frames <= 5:
            raise ValueError(f"debounce_frames should be between 3 and 5, got {debounce_frames}")
        self.debounce_frames = debounce_frames
        self.pinch_threshold = pinch_threshold
        self.missing_reset_frames = missing_reset_frames
        self.circle_config = circle_config or CircleConfig()
        self._tracks: dict[int, _DebounceTrack] = {}

    def reset(self) -> None:
        """Clear all debouncing and circle trajectory history."""
        self._tracks.clear()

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

    def update(self, detections: Iterable[HandDetection]) -> tuple[list[HandGestureState], list[GestureEvent]]:
        """Process current frame's HandDetections and return per-hand states + all emitted events."""
        det_list = list(detections)
        seen_ids = {det.hand_id for det in det_list}
        all_events: list[GestureEvent] = []
        states: list[HandGestureState] = []

        # Handle missing hands cleanly so active PINCH/POINT gestures terminate
        expired_ids: list[int] = []
        for hand_id, track in self._tracks.items():
            if hand_id in seen_ids:
                continue
            track.missing_frames += 1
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
                expired_ids.append(hand_id)

        for hand_id in expired_ids:
            del self._tracks[hand_id]

        for det in det_list:
            pts = np.asarray(det.keypoints, dtype=np.float32)
            palm_size = det.palm_size if det.palm_size > 0 else compute_palm_size(pts)
            palm_center = det.palm_center if det.palm_center else compute_palm_center(pts)
            pinch_pt = (
                float((pts[THUMB_TIP_IDX, 0] + pts[INDEX_TIP_IDX, 0]) * 0.5),
                float((pts[THUMB_TIP_IDX, 1] + pts[INDEX_TIP_IDX, 1]) * 0.5),
            )
            index_tip = (float(pts[INDEX_TIP_IDX, 0]), float(pts[INDEX_TIP_IDX, 1]))

            raw_gesture, norm_pinch = classify_gesture(
                pts,
                palm_size=palm_size,
                pinch_threshold=self.pinch_threshold,
            )

            track = self._tracks.get(det.hand_id)
            if track is None:
                track = _DebounceTrack(
                    circle_detector=CircleDetector(config=self.circle_config)
                )
                self._tracks[det.hand_id] = track

            track.missing_frames = 0
            track.last_palm_center = palm_center
            track.last_palm_size = palm_size
            track.last_pinch_point = pinch_pt
            track.last_index_tip = index_tip

            if raw_gesture == track.candidate:
                track.candidate_count += 1
            else:
                track.candidate = raw_gesture
                track.candidate_count = 1

            prev_confirmed = track.confirmed
            new_confirmed = prev_confirmed
            if track.candidate_count >= self.debounce_frames:
                new_confirmed = track.candidate
                track.confirmed = new_confirmed

            events = self._transition_events(
                hand_id=det.hand_id,
                prev_confirmed=prev_confirmed,
                new_confirmed=new_confirmed,
                palm_center=palm_center,
                palm_size=palm_size,
                pinch_point=pinch_pt,
                index_tip=index_tip,
            )

            # Track index fingertip circle motion while pointing is active
            is_pointing = new_confirmed == GestureType.POINT
            circle_match = track.circle_detector.update(
                point=index_tip,
                palm_size=palm_size,
                is_pointing=is_pointing,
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
                    )
                )

            all_events.extend(events)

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
                    normalized_pinch_distance=norm_pinch,
                    circle_trajectory=track.circle_detector.trajectory,
                    circle_center=circle_match.center if circle_match else None,
                    circle_radius=circle_match.radius if circle_match else None,
                )
            )

        return states, all_events
