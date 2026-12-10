"""Hand keypoint detector with EMA smoothing and palm geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from ultralytics import YOLO

# Ultralytics 21-keypoint hand indices
WRIST_IDX = 0
INDEX_MCP_IDX = 5
MIDDLE_MCP_IDX = 9
RING_MCP_IDX = 13
PINKY_MCP_IDX = 17
PALM_KEYPOINT_INDICES: tuple[int, ...] = (
    WRIST_IDX,
    INDEX_MCP_IDX,
    MIDDLE_MCP_IDX,
    RING_MCP_IDX,
    PINKY_MCP_IDX,
)


@dataclass
class HandDetection:
    """Processed single-hand detection result."""

    hand_id: int
    keypoints: np.ndarray  # (21, 2) smoothed coordinates
    raw_keypoints: np.ndarray  # (21, 2) unsmoothed coordinates
    confidence: float
    palm_center: tuple[float, float]
    palm_size: float
    bbox: Optional[tuple[float, float, float, float]] = None


def compute_palm_center(keypoints: np.ndarray) -> tuple[float, float]:
    """Compute palm center as mean of wrist and four MCP knuckles (0, 5, 9, 13, 17)."""
    pts = np.asarray(keypoints, dtype=np.float32)
    if pts.shape != (21, 2):
        raise ValueError(f"Expected keypoints shape (21, 2), got {pts.shape}")
    palm_pts = pts[list(PALM_KEYPOINT_INDICES)]
    center = palm_pts.mean(axis=0)
    return float(center[0]), float(center[1])


def compute_palm_size(keypoints: np.ndarray) -> float:
    """Compute palm size as Euclidean distance from wrist (0) to middle MCP (9)."""
    pts = np.asarray(keypoints, dtype=np.float32)
    if pts.shape != (21, 2):
        raise ValueError(f"Expected keypoints shape (21, 2), got {pts.shape}")
    return float(np.linalg.norm(pts[MIDDLE_MCP_IDX] - pts[WRIST_IDX]))


def apply_ema(
    prev_keypoints: Optional[np.ndarray],
    current_keypoints: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Apply exponential moving average smoothing to (21, 2) keypoints."""
    curr = np.asarray(current_keypoints, dtype=np.float32)
    if prev_keypoints is None:
        return curr.copy()
    return (alpha * curr + (1.0 - alpha) * prev_keypoints).astype(np.float32)


@dataclass
class _HandTrack:
    hand_id: int
    smoothed_keypoints: np.ndarray
    palm_center: tuple[float, float]
    palm_size: float
    missed_frames: int = 0


class HandDetector:
    """YOLO11n-pose hand detector with single-load weights, multi-hand tracking, and EMA."""

    def __init__(
        self,
        model_path: str | Path = "best.pt",
        conf: float = 0.35,
        ema_alpha: float = 0.45,
        max_det: int = 2,
        max_missed_frames: int = 5,
        imgsz: int = 416,
        device: Optional[str | int] = None,
        _model: Any = None,
    ) -> None:
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")

        self.conf = conf
        self.ema_alpha = ema_alpha
        self.max_det = max_det
        self.max_missed_frames = max_missed_frames
        self.imgsz = imgsz
        self.device = device
        self.model_path = Path(model_path)

        if _model is not None:
            self.model = _model
        else:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Trained hand pose weights not found at '{self.model_path.resolve()}'. "
                    "Train with doctor_strange_hand_training.ipynb and place best.pt there."
                )
            # Load model exactly once during initialization
            self.model = YOLO(str(self.model_path))

        self._tracks: dict[int, _HandTrack] = {}
        self._next_hand_id = 0

    def reset(self) -> None:
        """Clear all EMA tracking state."""
        self._tracks.clear()
        self._next_hand_id = 0

    def _associate_tracks(
        self,
        raw_hands: Sequence[tuple[np.ndarray, float, Optional[tuple[float, float, float, float]]]],
    ) -> list[HandDetection]:
        """Match detected hands to active tracks, apply EMA smoothing, and expire stale tracks."""
        if not raw_hands:
            for track in self._tracks.values():
                track.missed_frames += 1
            self._prune_expired_tracks()
            return []

        candidates = []
        for kpts, score, bbox in raw_hands:
            pts = np.asarray(kpts, dtype=np.float32)
            if pts.shape != (21, 2):
                continue
            center = compute_palm_center(pts)
            size = compute_palm_size(pts)
            candidates.append((pts, float(score), bbox, center, size))

        if not candidates:
            for track in self._tracks.values():
                track.missed_frames += 1
            self._prune_expired_tracks()
            return []

        unmatched_tracks = set(self._tracks.keys())
        matched_pairs: list[tuple[int, int]] = []  # (candidate_idx, track_id)

        if unmatched_tracks:
            # Build all candidate-track distances and greedily assign closest valid pairs
            pairs = []
            for c_idx, (_, _, _, c_center, c_size) in enumerate(candidates):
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

        # Age unmatched tracks
        for t_id in unmatched_tracks:
            self._tracks[t_id].missed_frames += 1

        candidate_to_track = dict(matched_pairs)
        detections: list[HandDetection] = []

        for c_idx, (raw_pts, score, bbox, _, _) in enumerate(candidates):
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
                track = _HandTrack(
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

    def process_results(self, results: Any) -> list[HandDetection]:
        """Extract raw keypoints from Ultralytics Results and update smoothed tracks."""
        if not results:
            return self._associate_tracks([])

        res = results[0]
        if res.keypoints is None or res.keypoints.xy is None or len(res.keypoints.xy) == 0:
            return self._associate_tracks([])

        kpts_xy = res.keypoints.xy.cpu().numpy()
        boxes_conf = (
            res.boxes.conf.cpu().numpy()
            if res.boxes is not None and res.boxes.conf is not None and len(res.boxes.conf) > 0
            else None
        )
        boxes_xyxy = (
            res.boxes.xyxy.cpu().numpy()
            if res.boxes is not None and res.boxes.xyxy is not None and len(res.boxes.xyxy) > 0
            else None
        )

        raw_hands: list[tuple[np.ndarray, float, Optional[tuple[float, float, float, float]]]] = []
        for idx in range(kpts_xy.shape[0]):
            pts = kpts_xy[idx]
            if pts.shape[0] < 21:
                continue
            pts = pts[:21, :2]
            # Ignore degenerate all-zero predictions
            if not np.any(pts):
                continue
            conf_val = float(boxes_conf[idx]) if boxes_conf is not None and idx < len(boxes_conf) else 1.0
            bbox_val = (
                tuple(float(v) for v in boxes_xyxy[idx])
                if boxes_xyxy is not None and idx < len(boxes_xyxy)
                else None
            )
            raw_hands.append((pts, conf_val, bbox_val))

        return self._associate_tracks(raw_hands)

    def detect(self, frame: np.ndarray) -> list[HandDetection]:
        """Run inference on a BGR frame and return smoothed HandDetection instances."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return self._associate_tracks([])

        predict_kwargs: dict[str, Any] = {
            "conf": self.conf,
            "max_det": self.max_det,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device

        results = self.model.predict(frame, **predict_kwargs)
        return self.process_results(results)
