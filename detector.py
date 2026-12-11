"""Hand keypoint detector with One Euro Filter smoothing and palm geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from ultralytics import YOLO

from filters import OneEuroFilter2D, OneEuroFilterTrack, OneEuroFilterConfig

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
    keypoint_confs: Optional[np.ndarray] = None  # (21,) per-keypoint confidences if available
    handedness: Optional[str] = None  # e.g., 'Left' or 'Right' when backend provides it
    handedness_score: Optional[float] = None
    visual_palm_center: Optional[tuple[float, float]] = None  # Heavier-smoothed anchor for visual effects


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
    """Internal tracking state for a single hand using One Euro Filter."""
    hand_id: int
    filter: OneEuroFilterTrack
    palm_center: tuple[float, float]
    palm_size: float
    missed_frames: int = 0
    anchor_filter: Optional[OneEuroFilter2D] = None
    visual_palm_center: Optional[tuple[float, float]] = None
    velocity: tuple[float, float] = (0.0, 0.0)
    last_ts: Optional[float] = None


class HandDetector:
    """YOLO11n-pose hand detector with single-load weights, multi-hand tracking, and One Euro Filter."""

    def __init__(
        self,
        model_path: str | Path = "best.pt",
        conf: float = 0.35,
        ema_alpha: float = 0.45,  # Kept for backward compatibility; ignored when using One Euro Filter
        max_det: int = 2,
        max_missed_frames: int = 5,
        imgsz: int = 416,
        device: Optional[str | int] = None,
        _model: Any = None,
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
        self.imgsz = imgsz
        self.device = device
        self.model_path = Path(model_path)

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
        """Clear all tracking state."""
        self._tracks.clear()
        self._next_hand_id = 0

    def _associate_tracks(
        self,
        raw_hands: Sequence[
            tuple[
                np.ndarray,
                float,
                Optional[tuple[float, float, float, float]],
                Optional[np.ndarray],
            ]
        ],
        timestamp_sec: Optional[float] = None,
    ) -> list[HandDetection]:
        """Match detected hands to active tracks, apply One Euro Filter smoothing, and expire stale tracks."""
        if not raw_hands:
            for track in self._tracks.values():
                track.missed_frames += 1
            self._prune_expired_tracks()
            return []

        candidates = []
        for item in raw_hands:
            kpts, score, bbox = item[0], item[1], item[2]
            kpt_conf = item[3] if len(item) > 3 else None
            pts = np.asarray(kpts, dtype=np.float32)
            if pts.shape != (21, 2):
                continue
            center = compute_palm_center(pts)
            size = compute_palm_size(pts)
            candidates.append((pts, float(score), bbox, kpt_conf, center, size))

        if not candidates:
            for track in self._tracks.values():
                track.missed_frames += 1
            self._prune_expired_tracks()
            return []

        unmatched_tracks = set(self._tracks.keys())
        matched_pairs: list[tuple[int, int]] = []  # (candidate_idx, track_id)

        if unmatched_tracks:
            # Build all candidate-track distances using velocity prediction and greedily assign closest valid pairs
            pairs = []
            for c_idx, (_, _, _, _, c_center, c_size) in enumerate(candidates):
                for t_id in unmatched_tracks:
                    track = self._tracks[t_id]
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
                        pairs.append((dist, c_idx, t_id))

            pairs.sort(key=lambda item: item[0])
            used_candidates: set[int] = set()
            for _, c_idx, t_id in pairs:
                if c_idx in used_candidates or t_id not in unmatched_tracks:
                    continue
                used_candidates.add(c_idx)
                unmatched_tracks.remove(t_id)
                matched_pairs.append((c_idx, t_id))

        # Age unmatched tracks and decay velocity
        for t_id in unmatched_tracks:
            tr = self._tracks[t_id]
            tr.missed_frames += 1
            tr.velocity = (tr.velocity[0] * 0.7, tr.velocity[1] * 0.7)

        candidate_to_track = dict(matched_pairs)
        detections: list[HandDetection] = []

        for c_idx, (raw_pts, score, bbox, kpt_conf, _, _) in enumerate(candidates):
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
                track = _HandTrack(
                    hand_id=t_id,
                    filter=oef_track,
                    palm_center=compute_palm_center(smoothed),
                    palm_size=compute_palm_size(smoothed),
                    missed_frames=0,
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

    def process_results(self, results: Any, timestamp_sec: Optional[float] = None) -> list[HandDetection]:
        """Extract raw keypoints from Ultralytics Results and update smoothed tracks."""
        if not results:
            return self._associate_tracks([], timestamp_sec)

        res = results[0]
        if res.keypoints is None or res.keypoints.xy is None or len(res.keypoints.xy) == 0:
            return self._associate_tracks([], timestamp_sec)

        kpts_xy = res.keypoints.xy.cpu().numpy()
        kpts_conf = (
            res.keypoints.conf.cpu().numpy()
            if getattr(res.keypoints, "conf", None) is not None
            else None
        )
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

        raw_hands: list[
            tuple[
                np.ndarray,
                float,
                Optional[tuple[float, float, float, float]],
                Optional[np.ndarray],
            ]
        ] = []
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
            kpt_conf_val = (
                kpts_conf[idx][:21].astype(np.float32)
                if kpts_conf is not None and idx < len(kpts_conf)
                else None
            )
            raw_hands.append((pts, conf_val, bbox_val, kpt_conf_val))

        return self._associate_tracks(raw_hands, timestamp_sec)

    def detect(self, frame: np.ndarray, timestamp_sec: Optional[float] = None) -> list[HandDetection]:
        """Run inference on a BGR frame and return smoothed HandDetection instances."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return self._associate_tracks([], timestamp_sec)

        predict_kwargs: dict[str, Any] = {
            "conf": self.conf,
            "max_det": self.max_det,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device

        results = self.model.predict(frame, **predict_kwargs)
        return self.process_results(results, timestamp_sec)


DETECTOR_BACKENDS: tuple[str, ...] = ("yolo", "mediapipe")


def create_detector(
    backend: str = "mediapipe",  # Changed default from "yolo" to "mediapipe"
    model_path: Optional[str | Path] = None,
    conf: float = 0.35,
    ema_alpha: float = 0.58,  # Kept for backward compatibility
    max_det: int = 2,
    running_mode: str = "IMAGE",
    # One Euro Filter parameters
    oef_min_cutoff: float = 1.0,
    oef_beta: float = 0.01,
    oef_d_cutoff: float = 1.0,
) -> Any:
    """Instantiate either the YOLO ('yolo') or MediaPipe ('mediapipe') hand detector."""
    key = backend.lower().strip()
    if key == "yolo":
        weights = Path("best.pt") if model_path is None else Path(model_path)
        return HandDetector(
            model_path=weights,
            conf=conf,
            ema_alpha=ema_alpha,
            max_det=max_det,
            oef_min_cutoff=oef_min_cutoff,
            oef_beta=oef_beta,
            oef_d_cutoff=oef_d_cutoff,
        )
    if key == "mediapipe":
        from mediapipe_detector import DEFAULT_TASK_PATH, MediaPipeHandDetector

        task_path = DEFAULT_TASK_PATH if model_path is None else Path(model_path)
        mp_conf = max(0.35, float(conf))
        return MediaPipeHandDetector(
            model_path=task_path,
            conf=mp_conf,
            ema_alpha=ema_alpha,
            max_det=max_det,
            running_mode=running_mode,
            oef_min_cutoff=oef_min_cutoff,
            oef_beta=oef_beta,
            oef_d_cutoff=oef_d_cutoff,
        )
    raise ValueError(f"Unknown detector backend '{backend}'. Choose from {DETECTOR_BACKENDS}.")