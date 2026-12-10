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
    apply_ema,
    compute_palm_center,
    compute_palm_size,
)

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
class _MPHandTrack:
    hand_id: int
    smoothed_keypoints: np.ndarray
    palm_center: tuple[float, float]
    palm_size: float
    missed_frames: int = 0


class MediaPipeHandDetector:
    """MediaPipe Tasks HandLandmarker backend with 2-hand tracking, handedness, and EMA."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_TASK_PATH,
        conf: float = 0.5,
        ema_alpha: float = 0.58,
        max_det: int = 2,
        max_missed_frames: int = 5,
        running_mode: str = "IMAGE",
        _landmarker: Any = None,
    ) -> None:
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")

        self.conf = conf
        self.ema_alpha = ema_alpha
        self.max_det = max_det
        self.max_missed_frames = max_missed_frames
        self.running_mode = running_mode.upper()
        self.model_path = Path(model_path)
        self._last_timestamp_ms = -1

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
        """Clear all EMA tracking state."""
        self._tracks.clear()
        self._next_hand_id = 0
        self._last_timestamp_ms = -1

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
            ]
        ],
    ) -> list[HandDetection]:
        if not raw_hands:
            for track in self._tracks.values():
                track.missed_frames += 1
            self._prune_expired_tracks()
            return []

        candidates = []
        for pts, score, bbox, kpt_conf, handedness, h_score in raw_hands:
            arr = np.asarray(pts, dtype=np.float32)
            if arr.shape != (21, 2):
                continue
            center = compute_palm_center(arr)
            size = compute_palm_size(arr)
            candidates.append((arr, float(score), bbox, kpt_conf, handedness, h_score, center, size))

        if not candidates:
            for track in self._tracks.values():
                track.missed_frames += 1
            self._prune_expired_tracks()
            return []

        unmatched_tracks = set(self._tracks.keys())
        matched_pairs: list[tuple[int, int]] = []
        if unmatched_tracks:
            pairs = []
            for c_idx, (_, _, _, _, _, _, c_center, c_size) in enumerate(candidates):
                for t_id in unmatched_tracks:
                    track = self._tracks[t_id]
                    dist = float(
                        np.hypot(
                            c_center[0] - track.palm_center[0],
                            c_center[1] - track.palm_center[1],
                        )
                    )
                    max_jump = max(140.0, 2.5 * max(track.palm_size, c_size, 1.0))
                    if dist <= max_jump:
                        pairs.append((dist, c_idx, t_id))

            pairs.sort(key=lambda item: item[0])
            used_candidates: set[int] = set()
            for _, c_idx, t_id in pairs:
                if c_idx in used_candidates or t_id not in unmatched_tracks:
                    continue
                used_candidates.add(c_idx)
                unmatched_tracks.remove(t_id)
                matched_pairs.append((c_idx, t_id))

        for t_id in unmatched_tracks:
            self._tracks[t_id].missed_frames += 1

        candidate_to_track = dict(matched_pairs)
        detections: list[HandDetection] = []

        for c_idx, (raw_pts, score, bbox, kpt_conf, handedness, h_score, _, _) in enumerate(candidates):
            if c_idx in candidate_to_track:
                t_id = candidate_to_track[c_idx]
                track = self._tracks[t_id]
                smoothed = apply_ema(track.smoothed_keypoints, raw_pts, self.ema_alpha)
                track.smoothed_keypoints = smoothed
                track.palm_center = compute_palm_center(smoothed)
                track.palm_size = compute_palm_size(smoothed)
                track.missed_frames = 0
            else:
                t_id = self._next_hand_id
                self._next_hand_id += 1
                smoothed = raw_pts.copy()
                track = _MPHandTrack(
                    hand_id=t_id,
                    smoothed_keypoints=smoothed,
                    palm_center=compute_palm_center(smoothed),
                    palm_size=compute_palm_size(smoothed),
                    missed_frames=0,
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

    def process_mp_result(self, result: Any, width: int, height: int) -> list[HandDetection]:
        """Convert MediaPipe HandLandmarkerResult into tracked HandDetections."""
        hand_lms_list = getattr(result, "hand_landmarks", None) or []
        if not hand_lms_list:
            return self._associate_tracks([])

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

            # Extract per-landmark confidence if visibility/presence is populated
            confs = []
            has_conf = False
            for lm in lms[:21]:
                pres = getattr(lm, "presence", None)
                vis = getattr(lm, "visibility", None)
                val = pres if pres is not None else vis
                if val is not None:
                    has_conf = True
                    confs.append(float(val))
                else:
                    confs.append(1.0)

            handedness_name: Optional[str] = None
            handedness_score = 1.0
            if idx < len(handedness_list) and handedness_list[idx]:
                cat = handedness_list[idx][0]
                handedness_name = getattr(cat, "category_name", None) or getattr(cat, "display_name", None)
                handedness_score = float(getattr(cat, "score", 1.0))

            x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
            x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
            kpt_conf_arr = (
                np.array(confs, dtype=np.float32)
                if has_conf
                else np.full(21, handedness_score, dtype=np.float32)
            )

            raw_hands.append(
                (
                    pts,
                    handedness_score,
                    (x1, y1, x2, y2),
                    kpt_conf_arr,
                    handedness_name,
                    handedness_score,
                )
            )

        return self._associate_tracks(raw_hands)

    def detect(self, frame: np.ndarray, timestamp_ms: Optional[int] = None) -> list[HandDetection]:
        """Run MediaPipe Hand Landmarker on a BGR frame and return HandDetections."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return self._associate_tracks([])

        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if self._mp_module is not None:
            mp_image = self._mp_module.Image(
                image_format=self._mp_module.ImageFormat.SRGB,
                data=rgb,
            )
        else:
            mp_image = rgb

        if self.running_mode == "VIDEO" and hasattr(self._landmarker, "detect_for_video"):
            ts = int(timestamp_ms) if timestamp_ms is not None else max(0, self._last_timestamp_ms + 33)
            if ts <= self._last_timestamp_ms:
                ts = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts
            result = self._landmarker.detect_for_video(mp_image, ts)
        else:
            result = self._landmarker.detect(mp_image)

        return self.process_mp_result(result, width=w, height=h)
