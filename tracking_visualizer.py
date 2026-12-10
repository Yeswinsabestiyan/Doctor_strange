"""Tracking visualization module for MediaPipe Hand Landmarker - Stage 3.

Dedicated tracking mode displaying:
- All 21 landmarks
- Finger skeleton connections
- Fingertip positions
- Palm and wrist positions
- Hand identity and handedness
- Tracking status
- FPS
- Raw versus smoothed landmark positions
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from detector import HandDetection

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

FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
FINGERTIP_LABELS: dict[int, str] = {
    4: "T",   # Thumb
    8: "I",   # Index
    12: "M",  # Middle
    16: "R",  # Ring
    20: "P",  # Pinky
}

PALM_CENTER_INDICES: tuple[int, ...] = (0, 5, 9, 13, 17)  # wrist + 4 MCPs
WRIST_IDX = 0


@dataclass
class TrackingStats:
    """Tracking statistics for display."""
    fps: float = 0.0
    total_hands: int = 0
    left_hand: bool = False
    right_hand: bool = False
    hand_ids: tuple[int, ...] = ()
    detection_confidences: tuple[float, ...] = ()
    handedness_scores: tuple[float, ...] = ()


class TrackingVisualizer:
    """Visualizes MediaPipe hand tracking with raw vs smoothed comparison."""

    def __init__(
        self,
        show_raw: bool = True,
        show_smoothed: bool = True,
        show_connections: bool = True,
        show_fingertips: bool = True,
        show_palm_center: bool = True,
        show_wrist: bool = True,
        show_handedness: bool = True,
        show_hand_id: bool = True,
        show_confidence: bool = True,
        show_fps: bool = True,
        show_stats: bool = True,
        show_legend: bool = True,
        raw_color: tuple[int, int, int] = (0, 100, 255),      # Blue for raw
        smoothed_color: tuple[int, int, int] = (0, 255, 100),  # Green for smoothed
        connection_color: tuple[int, int, int] = (0, 200, 255),
        palm_color: tuple[int, int, int] = (255, 200, 0),
        wrist_color: tuple[int, int, int] = (255, 100, 255),
        fingertip_color: tuple[int, int, int] = (0, 255, 255),
        text_color: tuple[int, int, int] = (220, 230, 240),
        bg_color: tuple[int, int, int] = (20, 25, 35),
    ) -> None:
        self.show_raw = show_raw
        self.show_smoothed = show_smoothed
        self.show_connections = show_connections
        self.show_fingertips = show_fingertips
        self.show_palm_center = show_palm_center
        self.show_wrist = show_wrist
        self.show_handedness = show_handedness
        self.show_hand_id = show_hand_id
        self.show_confidence = show_confidence
        self.show_fps = show_fps
        self.show_stats = show_stats
        self.show_legend = show_legend

        self.raw_color = raw_color
        self.smoothed_color = smoothed_color
        self.connection_color = connection_color
        self.palm_color = palm_color
        self.wrist_color = wrist_color
        self.fingertip_color = fingertip_color
        self.text_color = text_color
        self.bg_color = bg_color

        self._prev_time = time.perf_counter()
        self._fps_ema = 0.0

    def update_fps(self) -> float:
        """Update and return current FPS."""
        now = time.perf_counter()
        dt = max(now - self._prev_time, 1e-4)
        self._prev_time = now
        inst_fps = 1.0 / dt
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.15 * inst_fps + 0.85 * self._fps_ema)
        return self._fps_ema

    def compute_stats(self, detections: list[HandDetection]) -> TrackingStats:
        """Compute tracking statistics from detections."""
        hand_ids = tuple(det.hand_id for det in detections)
        confidences = tuple(det.confidence for det in detections)
        handedness_scores = tuple(det.handedness_score or 0.0 for det in detections)
        left_hand = any(det.handedness == "Left" for det in detections)
        right_hand = any(det.handedness == "Right" for det in detections)

        return TrackingStats(
            fps=self._fps_ema,
            total_hands=len(detections),
            left_hand=left_hand,
            right_hand=right_hand,
            hand_ids=hand_ids,
            detection_confidences=confidences,
            handedness_scores=handedness_scores,
        )

    def draw_landmarks(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        color: tuple[int, int, int],
        radius: int = 3,
        thickness: int = -1,
        indices: Optional[tuple[int, ...]] = None,
    ) -> dict[int, tuple[int, int]]:
        """Draw landmarks and return valid point coordinates."""
        valid_pts = {}
        if keypoints is None or keypoints.shape[0] < 21:
            return valid_pts

        idxs = indices if indices is not None else range(21)
        for idx in idxs:
            x, y = float(keypoints[idx, 0]), float(keypoints[idx, 1])
            if x <= 0.0 and y <= 0.0:
                continue
            pt = (int(round(x)), int(round(y)))
            valid_pts[idx] = pt
            cv2.circle(frame, pt, radius, color, thickness, cv2.LINE_AA)

        return valid_pts

    def draw_connections(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        color: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        """Draw hand skeleton connections."""
        if keypoints is None or keypoints.shape[0] < 21:
            return

        valid_pts = {}
        for idx in range(21):
            x, y = float(keypoints[idx, 0]), float(keypoints[idx, 1])
            if x > 0.0 or y > 0.0:
                valid_pts[idx] = (int(round(x)), int(round(y)))

        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx in valid_pts and end_idx in valid_pts:
                cv2.line(frame, valid_pts[start_idx], valid_pts[end_idx], color, thickness, cv2.LINE_AA)

    def draw_fingertips(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        color: tuple[int, int, int],
        label_color: Optional[tuple[int, int, int]] = None,
    ) -> None:
        """Draw fingertip markers with labels."""
        if keypoints is None or keypoints.shape[0] < 21:
            return

        label_color = label_color or color
        for idx in FINGERTIP_INDICES:
            x, y = float(keypoints[idx, 0]), float(keypoints[idx, 1])
            if x <= 0.0 and y <= 0.0:
                continue
            pt = (int(round(x)), int(round(y)))
            # Outer circle
            cv2.circle(frame, pt, 8, color, 2, cv2.LINE_AA)
            # Inner filled
            cv2.circle(frame, pt, 4, color, -1, cv2.LINE_AA)
            # Label
            label = FINGERTIP_LABELS.get(idx, str(idx))
            cv2.putText(
                frame,
                label,
                (pt[0] + 10, pt[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                label_color,
                1,
                cv2.LINE_AA,
            )

    def draw_palm_center(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        color: tuple[int, int, int],
        label: str = "PALM",
    ) -> Optional[tuple[int, int]]:
        """Draw palm center (mean of wrist + 4 MCPs)."""
        if keypoints is None or keypoints.shape[0] < 21:
            return None

        palm_pts = keypoints[list(PALM_CENTER_INDICES)]
        if not np.any(palm_pts):
            return None

        center = palm_pts.mean(axis=0)
        cx, cy = int(round(center[0])), int(round(center[1]))
        cv2.circle(frame, (cx, cy), 6, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 10, color, 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            label,
            (cx + 12, cy - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
        return (cx, cy)

    def draw_wrist(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        color: tuple[int, int, int],
        label: str = "WRIST",
    ) -> Optional[tuple[int, int]]:
        """Draw wrist position."""
        if keypoints is None or keypoints.shape[0] < 21:
            return None

        x, y = float(keypoints[WRIST_IDX, 0]), float(keypoints[WRIST_IDX, 1])
        if x <= 0.0 and y <= 0.0:
            return None

        pt = (int(round(x)), int(round(y)))
        cv2.circle(frame, pt, 6, color, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 10, color, 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            label,
            (pt[0] + 12, pt[1] + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )
        return pt

    def draw_hand_info(
        self,
        frame: np.ndarray,
        detection: HandDetection,
        stats: TrackingStats,
        x_offset: int = 10,
        y_start: int = 10,
    ) -> int:
        """Draw hand identity, handedness, confidence info. Returns next Y position."""
        y = y_start
        hand_id = detection.hand_id
        handedness = detection.handedness or "?"
        h_score = detection.handedness_score or 0.0
        conf = detection.confidence

        # Hand ID and handedness
        if self.show_hand_id or self.show_handedness:
            id_text = f"Hand #{hand_id}"
            if self.show_handedness:
                id_text += f" [{handedness}] ({h_score:.2f})"
            cv2.putText(
                frame,
                id_text,
                (x_offset, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                self.text_color,
                1,
                cv2.LINE_AA,
            )
            y += 24

        # Confidence
        if self.show_confidence:
            cv2.putText(
                frame,
                f"Conf: {conf:.2f}",
                (x_offset, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 150) if conf > 0.7 else (0, 200, 255) if conf > 0.4 else (0, 100, 255),
                1,
                cv2.LINE_AA,
            )
            y += 22

        # Per-keypoint confidence summary
        if detection.keypoint_confs is not None and len(detection.keypoint_confs) == 21:
            mean_kpt = float(np.mean(detection.keypoint_confs))
            min_kpt = float(np.min(detection.keypoint_confs))
            cv2.putText(
                frame,
                f"Kpt Conf: mean={mean_kpt:.2f} min={min_kpt:.2f}",
                (x_offset, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (180, 200, 220),
                1,
                cv2.LINE_AA,
            )
            y += 20

        return y

    def draw_stats_panel(
        self,
        frame: np.ndarray,
        stats: TrackingStats,
        x: int = 10,
        y: int = 10,
    ) -> None:
        """Draw tracking statistics panel."""
        if not self.show_stats:
            return

        h, w = frame.shape[:2]
        panel_w, panel_h = 280, 160
        x0, y0 = max(10, w - panel_w - 10), y

        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), self.bg_color, -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0.0, frame)
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (60, 120, 180), 1)

        # Title
        cv2.putText(
            frame,
            "TRACKING STATS",
            (x0 + 10, y0 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (80, 220, 255),
            1,
            cv2.LINE_AA,
        )

        # FPS
        if self.show_fps:
            cv2.putText(
                frame,
                f"FPS: {stats.fps:.1f}",
                (x0 + 10, y0 + 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (110, 255, 160),
                1,
                cv2.LINE_AA,
            )

        # Hands detected
        cv2.putText(
            frame,
            f"Hands: {stats.total_hands}/2",
            (x0 + 10, y0 + 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 230, 240),
            1,
            cv2.LINE_AA,
        )

        # Handedness
        lr_text = ""
        if stats.left_hand:
            lr_text += "L "
        if stats.right_hand:
            lr_text += "R "
        cv2.putText(
            frame,
            f"Sides: {lr_text.strip() or 'none'}",
            (x0 + 10, y0 + 96),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 230, 240),
            1,
            cv2.LINE_AA,
        )

        # Hand IDs
        if stats.hand_ids:
            id_text = "IDs: " + ", ".join(str(hid) for hid in stats.hand_ids)
            cv2.putText(
                frame,
                id_text,
                (x0 + 10, y0 + 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 220, 240),
                1,
                cv2.LINE_AA,
            )

        # Confidences
        if stats.detection_confidences:
            conf_text = "Confs: " + "  ".join(f"{c:.2f}" for c in stats.detection_confidences)
            cv2.putText(
                frame,
                conf_text,
                (x0 + 10, y0 + 142),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (180, 200, 220),
                1,
                cv2.LINE_AA,
            )

    def draw_legend(
        self,
        frame: np.ndarray,
        x: int = 10,
        y: int = 10,
    ) -> None:
        """Draw color legend for raw vs smoothed."""
        if not self.show_legend:
            return

        items = []
        if self.show_raw:
            items.append(("Raw landmarks", self.raw_color))
        if self.show_smoothed:
            items.append(("Smoothed landmarks", self.smoothed_color))
        if self.show_connections:
            items.append(("Skeleton", self.connection_color))
        if self.show_fingertips:
            items.append(("Fingertips", self.fingertip_color))
        if self.show_palm_center:
            items.append(("Palm center", self.palm_color))
        if self.show_wrist:
            items.append(("Wrist", self.wrist_color))

        if not items:
            return

        h, w = frame.shape[:2]
        box_w = 210
        box_h = 34 + len(items) * 16 + 6
        x0 = max(10, w - box_w - 10)
        y0 = max(10, h - box_h - 10)

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), self.bg_color, -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0.0, frame)
        cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (60, 120, 180), 1)

        cv2.putText(
            frame,
            "LEGEND:",
            (x0 + 8, y0 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (80, 220, 255),
            1,
            cv2.LINE_AA,
        )

        for i, (label, color) in enumerate(items):
            yy = y0 + 36 + i * 16
            cv2.circle(frame, (x0 + 12, yy - 4), 5, color, -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                label,
                (x0 + 24, yy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                self.text_color,
                1,
                cv2.LINE_AA,
            )

    def render(
        self,
        frame: np.ndarray,
        detections: list[HandDetection],
    ) -> np.ndarray:
        """Render tracking visualization on frame."""
        if frame is None or frame.size == 0:
            return frame

        output = frame.copy()
        stats = self.compute_stats(detections)

        # Draw each hand
        for i, det in enumerate(detections):
            raw_kpts = det.raw_keypoints
            smooth_kpts = det.keypoints

            # Draw connections (use smoothed for stable skeleton)
            if self.show_connections and smooth_kpts is not None:
                self.draw_connections(output, smooth_kpts, self.connection_color, thickness=2)

            # Draw raw landmarks (blue)
            if self.show_raw and raw_kpts is not None:
                self.draw_landmarks(output, raw_kpts, self.raw_color, radius=3)

            # Draw smoothed landmarks (green)
            if self.show_smoothed and smooth_kpts is not None:
                self.draw_landmarks(output, smooth_kpts, self.smoothed_color, radius=4)

            # Draw fingertip markers
            if self.show_fingertips and smooth_kpts is not None:
                self.draw_fingertips(output, smooth_kpts, self.fingertip_color)

            # Draw palm center
            if self.show_palm_center and smooth_kpts is not None:
                self.draw_palm_center(output, smooth_kpts, self.palm_color, "PALM")

            # Draw wrist
            if self.show_wrist and smooth_kpts is not None:
                self.draw_wrist(output, smooth_kpts, self.wrist_color, "WRIST")

            # Draw hand info (left side, stacked)
            y_pos = 10 + i * 110
            self.draw_hand_info(output, det, stats, x_offset=10, y_start=y_pos)

        # Draw stats panel (top-right)
        self.draw_stats_panel(output, stats)

        # Draw legend (bottom-right)
        self.draw_legend(output)

        return output


def run_tracking_demo(
    camera_index: int = 0,
    model_path: str = "assets/hand_landmarker.task",
    conf: float = 0.5,
    ema_alpha: float = 0.58,
    max_det: int = 2,
    running_mode: str = "VIDEO",
    width: int = 640,
    height: int = 480,
) -> bool:
    """Run standalone tracking visualization demo."""
    from mediapipe_detector import MediaPipeHandDetector, ensure_hand_landmarker_model

    # Ensure model exists
    ensure_hand_landmarker_model(model_path)

    # Create detector
    detector = MediaPipeHandDetector(
        model_path=model_path,
        conf=conf,
        ema_alpha=ema_alpha,
        max_det=max_det,
        running_mode=running_mode,
    )

    # Create visualizer
    visualizer = TrackingVisualizer()

    # Open webcam
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"ERROR: Could not open webcam (index={camera_index}).")
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    print("Hand Tracking Visualization Demo")
    print("Keys: Q=Quit  R=Toggle Raw  S=Toggle Smoothed  C=Toggle Connections")
    print("      F=Toggle Fingertips  P=Toggle Palm  W=Toggle Wrist")
    print("      H=Toggle Handedness  I=Toggle IDs  N=Toggle Confidence")
    print("      T=Toggle Stats  L=Toggle Legend  V=Toggle FPS")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to capture frame.")
                break

            frame = cv2.flip(frame, 1)  # Mirror for natural interaction

            # Detect hands
            timestamp_ms = int(time.monotonic() * 1000)
            detections = detector.detect(frame, timestamp_ms=timestamp_ms)

            # Update FPS
            visualizer.update_fps()

            # Render visualization
            output = visualizer.render(frame, detections)

            cv2.imshow("Hand Tracking Visualization", output)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("r"), ord("R")):
                visualizer.show_raw = not visualizer.show_raw
            elif key in (ord("s"), ord("S")):
                visualizer.show_smoothed = not visualizer.show_smoothed
            elif key in (ord("c"), ord("C")):
                visualizer.show_connections = not visualizer.show_connections
            elif key in (ord("f"), ord("F")):
                visualizer.show_fingertips = not visualizer.show_fingertips
            elif key in (ord("p"), ord("P")):
                visualizer.show_palm_center = not visualizer.show_palm_center
            elif key in (ord("w"), ord("W")):
                visualizer.show_wrist = not visualizer.show_wrist
            elif key in (ord("h"), ord("H")):
                visualizer.show_handedness = not visualizer.show_handedness
            elif key in (ord("i"), ord("I")):
                visualizer.show_hand_id = not visualizer.show_hand_id
            elif key in (ord("n"), ord("N")):
                visualizer.show_confidence = not visualizer.show_confidence
            elif key in (ord("t"), ord("T")):
                visualizer.show_stats = not visualizer.show_stats
            elif key in (ord("l"), ord("L")):
                visualizer.show_legend = not visualizer.show_legend
            elif key in (ord("v"), ord("V")):
                visualizer.show_fps = not visualizer.show_fps

    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print("Camera released and windows closed.")

    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MediaPipe Hand Tracking Visualization")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--model", default="assets/hand_landmarker.task", help="Path to MediaPipe task model")
    parser.add_argument("--conf", type=float, default=0.5, help="Detection confidence threshold")
    parser.add_argument("--ema", type=float, default=0.58, help="EMA smoothing factor (0-1]")
    parser.add_argument("--max-det", type=int, default=2, help="Maximum hands to detect")
    parser.add_argument("--mode", default="VIDEO", choices=["IMAGE", "VIDEO"], help="Running mode")
    parser.add_argument("--width", type=int, default=640, help="Frame width")
    parser.add_argument("--height", type=int, default=480, help="Frame height")

    args = parser.parse_args()

    ok = run_tracking_demo(
        camera_index=args.camera,
        model_path=args.model,
        conf=args.conf,
        ema_alpha=args.ema,
        max_det=args.max_det,
        running_mode=args.mode,
        width=args.width,
        height=args.height,
    )
    raise SystemExit(0 if ok else 1)