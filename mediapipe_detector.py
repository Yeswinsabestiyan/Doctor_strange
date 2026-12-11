"""MediaPipe Hand Landmarker backend producing 21-keypoint HandDetection results."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from detector import (
    HandDetection,
    compute_palm_center,
    compute_palm_size,
)
from filters import OneEuroFilter2D, OneEuroFilterTrack, OneEuroFilterConfig

# Standard 21-landmark hand skeleton connections (MediaPipe hand landmarks)
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm bridge (MCP joints)
    (5, 9), (9, 13), (13, 17),
)

FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)  # thumb, index, middle, ring, pinky tips
PALM_CENTER_INDICES: tuple[int, ...] = (0, 5, 9, 13, 17)  # wrist + 4 MCPs

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_TASK_PATH = Path("assets/hand_landmarker.task")


def ensure_hand_landmarker_model(model_path: str | Path = DEFAULT_TASK_PATH) -> Path:
    """Ensure the official MediaPipe hand_landmarker.task model exists locally."""
    path = Path(model_path)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe Hand Landmarker task model to {path}...")
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, path)
    return path


@dataclass
class HandWorldLandmarks:
    """World-space 3D landmarks for a detected hand (meters, origin at wrist)."""
    landmarks: np.ndarray      # (21, 3) - x, y, z in meters
    confidence: float          # overall hand presence confidence
    handedness: Optional[str]  # 'Left' or 'Right'
    handedness_score: float


@dataclass
class _MPHandTrack:
    """Internal tracking state for a single hand using One Euro Filter."""
    hand_id: int
    filter: OneEuroFilterTrack
    palm_center: tuple[float, float]
    palm_size: float
    missed_frames: int = 0
    handedness: Optional[str] = None
    handedness_score: float = 1.0
    last_world_landmarks: Optional[HandWorldLandmarks] = None
    keypoint_confs: Optional[np.ndarray] = None
    anchor_filter: Optional[OneEuroFilter2D] = None
    visual_palm_center: Optional[tuple[float, float]] = None
    velocity: tuple[float, float] = (0.0, 0.0)
    last_ts: Optional[float] = None


class MediaPipeHandDetector:
    """MediaPipe Tasks HandLandmarker backend with 2-hand tracking, handedness, and One Euro Filter."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_TASK_PATH,
        conf: float = 0.5,
        ema_alpha: float = 0.58,  # Kept for backward compatibility; ignored when using One Euro Filter
        max_det: int = 2,
        max_missed_frames: int = 5,
        running_mode: str = "IMAGE",
        _landmarker: Any = None,
        # One Euro Filter parameters
        oef_min_cutoff: float = 1.0,
        oef_beta: float = 0.01,
        oef_d_cutoff: float = 1.0,
        anchor_min_cutoff: float = 0.5,
        anchor_beta: float = 0.004,
    ) -> None:
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")

        self.conf = conf
        self.ema_alpha = ema_alpha  # Kept for backward compatibility
        self.max_det = max_det
        self.max_missed_frames = max_missed_frames
        self.running_mode = running_mode.upper()
        self.model_path = Path(model_path)
        self._last_timestamp_ms = -1
        self._last_timestamp_sec = -1.0  # For One Euro Filter timing (seconds)

        # Separate One Euro Filter configurations: responsive for classification, smoother for visual anchors
        self._oef_config = OneEuroFilterConfig(
            min_cutoff=oef_min_cutoff,
            beta=oef_beta,
            d_cutoff=oef_d_cutoff,
        )
        self._anchor_oef_config = OneEuroFilterConfig(
            min_cutoff=anchor_min_cutoff,
            beta=anchor_beta,
            d_cutoff=oef_d_cutoff,
        )

        if _landmarker is not None:
            self._landmarker = _landmarker
            self._mp_module = None
        else:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            resolved = ensure_hand_landmarker_model(self.model_path)
            mode = (
                vision.RunningMode.VIDEO
                if self.running_mode == "VIDEO"
                else vision.RunningMode.IMAGE
            )
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(resolved)),
                running_mode=mode,
                num_hands=max_det,
                min_hand_detection_confidence=conf,
                min_hand_presence_confidence=conf,
                min_tracking_confidence=conf,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._mp_module = mp

        self._tracks: dict[int, _MPHandTrack] = {}
        self._next_hand_id = 0

    def close(self) -> None:
        if self._landmarker is not None and hasattr(self._landmarker, "close"):
            self._landmarker.close()

    def reset(self) -> None:
        """Clear all tracking state."""
        self._tracks.clear()
        self._next_hand_id = 0
        self._last_timestamp_ms = -1
        self._last_timestamp_sec = -1.0

    def _associate_tracks(
        self,
        raw_hands: Sequence[
            tuple[
                np.ndarray,
                float,
                Optional[tuple[float, float, float, float]],
                Optional[np.ndarray],
                Optional[str],
                Optional[float],
                Optional[HandWorldLandmarks],
            ]
        ],
        timestamp_sec: Optional[float] = None,
    ) -> list[HandDetection]:
        if not raw_hands:
            for track in self._tracks.values():
                track.missed_frames += 1
            self._prune_expired_tracks()
            return []

        candidates = []
        for pts, score, bbox, kpt_conf, handedness, h_score, world_lms in raw_hands:
            arr = np.asarray(pts, dtype=np.float32)
            if arr.shape != (21, 2):
                continue
            center = compute_palm_center(arr)
            size = compute_palm_size(arr)
            candidates.append((arr, float(score), bbox, kpt_conf, handedness, h_score, world_lms, center, size))

        if not candidates:
            for track in self._tracks.values():
                track.missed_frames += 1
            self._prune_expired_tracks()
            return []

        unmatched_tracks = set(self._tracks.keys())
        matched_pairs: list[tuple[int, int]] = []
        if unmatched_tracks:
            pairs = []
            for c_idx, (_, _, _, _, c_handedness, _, _, c_center, c_size) in enumerate(candidates):
                for t_id in unmatched_tracks:
                    track = self._tracks[t_id]
                    # Use handedness as strong prior for identity: prefer matching same handedness
                    handedness_match = (
                        c_handedness is not None
                        and track.handedness is not None
                        and c_handedness == track.handedness
                    )
                    dt_pred = (
                        min(0.25, max(0.0, timestamp_sec - track.last_ts))
                        if (timestamp_sec is not None and track.last_ts is not None)
                        else (1.0 / 30.0)
                    )
                    pred_x = track.palm_center[0] + track.velocity[0] * dt_pred
                    pred_y = track.palm_center[1] + track.velocity[1] * dt_pred
                    dist = float(np.hypot(c_center[0] - pred_x, c_center[1] - pred_y))
                    max_jump = max(140.0, 2.5 * max(track.palm_size, c_size, 1.0))
                    if dist <= max_jump:
                        # Prefer same-handedness matches by reducing effective distance
                        effective_dist = dist * (0.7 if handedness_match else 1.0)
                        pairs.append((effective_dist, c_idx, t_id))

            pairs.sort(key=lambda item: item[0])
            used_candidates: set[int] = set()
            for _, c_idx, t_id in pairs:
                if c_idx in used_candidates or t_id not in unmatched_tracks:
                    continue
                used_candidates.add(c_idx)
                unmatched_tracks.remove(t_id)
                matched_pairs.append((c_idx, t_id))

        for t_id in unmatched_tracks:
            tr = self._tracks[t_id]
            tr.missed_frames += 1
            tr.velocity = (tr.velocity[0] * 0.7, tr.velocity[1] * 0.7)

        candidate_to_track = dict(matched_pairs)
        detections: list[HandDetection] = []

        for c_idx, (raw_pts, score, bbox, kpt_conf, handedness, h_score, world_lms, _, _) in enumerate(candidates):
            if c_idx in candidate_to_track:
                t_id = candidate_to_track[c_idx]
                track = self._tracks[t_id]
                prev_center = track.palm_center
                # Use One Euro Filter for smoothing
                smoothed = track.filter.update(raw_pts, timestamp_sec)
                new_center = compute_palm_center(smoothed)
                dt_v = (
                    max(1e-3, timestamp_sec - track.last_ts)
                    if (timestamp_sec is not None and track.last_ts is not None and timestamp_sec > track.last_ts)
                    else (1.0 / 30.0)
                )
                inst_vx = (new_center[0] - prev_center[0]) / dt_v
                inst_vy = (new_center[1] - prev_center[1]) / dt_v
                track.velocity = (
                    0.5 * inst_vx + 0.5 * track.velocity[0],
                    0.5 * inst_vy + 0.5 * track.velocity[1],
                )
                track.palm_center = new_center
                track.palm_size = compute_palm_size(smoothed)
                if track.anchor_filter is not None:
                    anchor_pts = track.anchor_filter.filter(raw_pts, timestamp_sec)
                    track.visual_palm_center = compute_palm_center(anchor_pts)
                track.last_ts = timestamp_sec
                track.missed_frames = 0
                track.handedness = handedness
                track.handedness_score = h_score
                track.keypoint_confs = kpt_conf
                track.last_world_landmarks = world_lms
            else:
                t_id = self._next_hand_id
                self._next_hand_id += 1
                # Create new One Euro Filter track
                oef_track = OneEuroFilterTrack(
                    hand_id=t_id,
                    num_keypoints=21,
                    freq=30.0,
                    min_cutoff=self._oef_config.min_cutoff,
                    beta=self._oef_config.beta,
                    d_cutoff=self._oef_config.d_cutoff,
                )
                anchor_filter = OneEuroFilter2D(
                    num_keypoints=21,
                    freq=30.0,
                    min_cutoff=self._anchor_oef_config.min_cutoff,
                    beta=self._anchor_oef_config.beta,
                    d_cutoff=self._anchor_oef_config.d_cutoff,
                )
                smoothed = oef_track.update(raw_pts, timestamp_sec)
                anchor_pts = anchor_filter.filter(raw_pts, timestamp_sec)
                track = _MPHandTrack(
                    hand_id=t_id,
                    filter=oef_track,
                    palm_center=compute_palm_center(smoothed),
                    palm_size=compute_palm_size(smoothed),
                    missed_frames=0,
                    handedness=handedness,
                    handedness_score=h_score,
                    last_world_landmarks=world_lms,
                    keypoint_confs=kpt_conf,
                    anchor_filter=anchor_filter,
                    visual_palm_center=compute_palm_center(anchor_pts),
                    velocity=(0.0, 0.0),
                    last_ts=timestamp_sec,
                )
                self._tracks[t_id] = track

            detections.append(
                HandDetection(
                    hand_id=t_id,
                    keypoints=smoothed.copy(),
                    raw_keypoints=raw_pts.copy(),
                    confidence=score,
                    palm_center=track.palm_center,
                    palm_size=track.palm_size,
                    bbox=bbox,
                    keypoint_confs=kpt_conf.copy() if kpt_conf is not None else None,
                    handedness=handedness,
                    handedness_score=h_score,
                    visual_palm_center=track.visual_palm_center,
                )
            )

        self._prune_expired_tracks()
        return detections

    def _prune_expired_tracks(self) -> None:
        expired = [
            t_id for t_id, track in self._tracks.items()
            if track.missed_frames > self.max_missed_frames
        ]
        for t_id in expired:
            del self._tracks[t_id]

    def process_mp_result(
        self,
        result: Any,
        width: int,
        height: int,
        min_hand_conf: float = 0.4,
        min_landmark_conf: float = 0.3,
        timestamp_sec: Optional[float] = None,
    ) -> list[HandDetection]:
        """Convert MediaPipe HandLandmarkerResult into tracked HandDetections with world landmarks."""
        hand_lms_list = getattr(result, "hand_landmarks", None) or []
        hand_world_lms_list = getattr(result, "hand_world_landmarks", None) or []
        if not hand_lms_list:
            return self._associate_tracks([], timestamp_sec=timestamp_sec)

        handedness_list = getattr(result, "handedness", None) or []
        raw_hands = []

        for idx, lms in enumerate(hand_lms_list):
            if len(lms) < 21:
                continue
            pts = np.array(
                [[float(lm.x) * width, float(lm.y) * height] for lm in lms[:21]],
                dtype=np.float32,
            )
            if not np.any(pts):
                continue

            # Extract per-landmark confidence if visibility/presence is populated.
            # MediaPipe Tasks NormalizedLandmark defaults presence/visibility to 0.0 when unpopulated.
            confs = []
            has_positive_conf = False
            for lm in lms[:21]:
                pres = getattr(lm, "presence", None)
                vis = getattr(lm, "visibility", None)
                val = pres if (pres is not None and float(pres) > 0.0) else vis
                if val is not None and float(val) > 0.0:
                    has_positive_conf = True
                    confs.append(float(val))
                else:
                    confs.append(1.0)

            kpt_conf_arr = np.array(confs, dtype=np.float32)

            # Confidence-based rejection only when landmark confidences are actually populated
            if has_positive_conf and float(np.mean(kpt_conf_arr)) < min_landmark_conf:
                continue

            handedness_name: Optional[str] = None
            handedness_score = 1.0
            if idx < len(handedness_list) and handedness_list[idx]:
                cat = handedness_list[idx][0]
                handedness_name = getattr(cat, "category_name", None) or getattr(cat, "display_name", None)
                handedness_score = float(getattr(cat, "score", 1.0))

            overall_conf = handedness_score
            if overall_conf < min_hand_conf:
                continue

            x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
            x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))

            # Extract world landmarks if available
            world_landmarks = None
            if idx < len(hand_world_lms_list) and hand_world_lms_list[idx]:
                w_lms = hand_world_lms_list[idx]
                if len(w_lms) >= 21:
                    world_pts = np.array(
                        [[float(lm.x), float(lm.y), float(lm.z)] for lm in w_lms[:21]],
                        dtype=np.float32,
                    )
                    world_landmarks = HandWorldLandmarks(
                        landmarks=world_pts,
                        confidence=overall_conf,
                        handedness=handedness_name,
                        handedness_score=handedness_score,
                    )

            raw_hands.append(
                (
                    pts,
                    overall_conf,
                    (x1, y1, x2, y2),
                    kpt_conf_arr,
                    handedness_name,
                    handedness_score,
                    world_landmarks,
                )
            )

        return self._associate_tracks(raw_hands, timestamp_sec=timestamp_sec)

    def detect(
        self,
        frame: np.ndarray,
        timestamp_ms: Optional[int] = None,
        min_hand_conf: float = 0.4,
        min_landmark_conf: float = 0.3,
        timestamp_sec: Optional[float] = None,
    ) -> list[HandDetection]:
        """Run MediaPipe Hand Landmarker on a BGR frame and return HandDetections."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return self._associate_tracks([], timestamp_sec=timestamp_sec)

        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if self._mp_module is not None:
            mp_image = self._mp_module.Image(
                image_format=self._mp_module.ImageFormat.SRGB,
                data=rgb,
            )
        else:
            mp_image = rgb

        # Compute consistent timestamps for both MediaPipe VIDEO mode (ms) and One Euro Filter (sec)
        if self.running_mode == "VIDEO" and hasattr(self._landmarker, "detect_for_video"):
            if timestamp_ms is not None:
                ts = int(timestamp_ms)
            elif timestamp_sec is not None:
                ts = int(round(float(timestamp_sec) * 1000.0))
            else:
                ts = max(0, self._last_timestamp_ms + 33)
            if ts <= self._last_timestamp_ms:
                ts = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts
            eff_ts_sec = float(timestamp_sec) if timestamp_sec is not None else ts / 1000.0
            result = self._landmarker.detect_for_video(mp_image, ts)
        else:
            if timestamp_sec is not None:
                eff_ts_sec = float(timestamp_sec)
            elif timestamp_ms is not None:
                eff_ts_sec = float(timestamp_ms) / 1000.0
            else:
                eff_ts_sec = None
            result = self._landmarker.detect(mp_image)

        return self.process_mp_result(
            result,
            width=w,
            height=h,
            min_hand_conf=min_hand_conf,
            min_landmark_conf=min_landmark_conf,
            timestamp_sec=eff_ts_sec,
        )