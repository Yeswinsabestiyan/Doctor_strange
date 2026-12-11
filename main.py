"""Main entry point for Doctor Strange YOLO Hand Gesture Magic."""

from __future__ import annotations

import argparse
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from detector import DETECTOR_BACKENDS, HandDetection, HandDetector, create_detector
from effects import EffectsManager
from gestures import (
    SENSITIVITY_LEVELS,
    CircleConfig,
    GestureEvent,
    GestureEventType,
    GestureRecognizer,
    GestureType,
    HandGestureState,
)
from pose_classifier import (
    SIX_SPELLS,
    SPELL_DISPLAY_NAMES,
    CalibratedPoseModel,
    MysticPoseClassifier,
    MysticSpell,
)
from test_model import draw_hand_annotations
from tracking_visualizer import run_tracking_demo


@dataclass
class HandCalibrator:
    """Measures user palm size and tracking stability over a short sample window."""

    target_frames: int = 25
    baseline_palm_px: float = 85.0
    active: bool = False
    total_frames: int = 0
    palm_samples: list[float] = field(default_factory=list)
    tip_samples: list[tuple[float, float]] = field(default_factory=list)
    calibrated: bool = False
    measured_palm_px: float = 85.0
    stability_pct: float = 100.0
    palm_scale_factor: float = 1.0
    summary_text: str = ""

    def start(self) -> None:
        self.active = True
        self.total_frames = 0
        self.palm_samples.clear()
        self.tip_samples.clear()
        self.summary_text = "Hold hand steady in view..."

    def reset(self) -> None:
        self.active = False
        self.total_frames = 0
        self.palm_samples.clear()
        self.tip_samples.clear()
        self.calibrated = False
        self.measured_palm_px = self.baseline_palm_px
        self.stability_pct = 100.0
        self.palm_scale_factor = 1.0
        self.summary_text = "Calibration reset to defaults"

    def update(self, detections: list[HandDetection]) -> bool:
        """Record one calibration frame; returns True on completion."""
        if not self.active:
            return False

        self.total_frames += 1
        if detections:
            det = detections[0]
            self.palm_samples.append(float(det.palm_size))
            self.tip_samples.append((float(det.keypoints[8, 0]), float(det.keypoints[8, 1])))

        if self.total_frames < self.target_frames:
            return False

        self.active = False
        if not self.palm_samples:
            self.stability_pct = 0.0
            self.summary_text = "Calibration failed: no hand detected"
            return True

        median_palm = float(np.median(self.palm_samples))
        detect_rate = len(self.palm_samples) / max(self.total_frames, 1)

        jitter_penalty = 0.0
        if len(self.tip_samples) >= 3:
            pts = np.array(self.tip_samples, dtype=np.float32)
            diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1) / max(median_palm, 1.0)
            # Only penalize high jitter; small natural drift stays near 100%
            jitter_penalty = max(0.0, float(np.median(diffs)) - 0.04) * 2.0

        self.measured_palm_px = median_palm
        self.stability_pct = max(0.0, min(100.0, (detect_rate - jitter_penalty) * 100.0))
        # Slightly adapt minimum circle radius for very close vs far hands
        raw_scale = (self.baseline_palm_px / max(median_palm, 20.0)) ** 0.25
        self.palm_scale_factor = max(0.78, min(1.28, raw_scale))
        self.calibrated = True
        self.summary_text = (
            f"Calibrated: palm {median_palm:.0f}px | stability {self.stability_pct:.0f}%"
        )
        return True

    @property
    def progress(self) -> float:
        if not self.active:
            return 1.0 if self.calibrated else 0.0
        return min(1.0, self.total_frames / max(self.target_frames, 1))


@dataclass
class AppUIState:
    """Interactive HUD, toggles, sensitivity, and transient message state."""

    show_debug: bool = False
    show_effects: bool = True
    show_guide: bool = False
    show_test_panel: bool = False
    sensitivity_idx: int = 1  # 'balanced'
    splash_remaining: float = 3.0
    sticky_banner: str = ""
    sticky_banner_timer: float = 0.0
    sticky_reset_reason: str = ""
    sticky_reset_timer: float = 0.0
    detect_ms: float = 0.0  # MediaPipe detection time in milliseconds

    @property
    def sensitivity_name(self) -> str:
        return SENSITIVITY_LEVELS[self.sensitivity_idx]

    def cycle_sensitivity(self, step: int = 1) -> str:
        self.sensitivity_idx = max(
            0, min(len(SENSITIVITY_LEVELS) - 1, self.sensitivity_idx + step)
        )
        if step > 0 and self.sensitivity_idx == len(SENSITIVITY_LEVELS) - 1:
            pass
        self.sticky_banner = f"SENSITIVITY: {self.sensitivity_name.upper()}"
        self.sticky_banner_timer = 1.6
        return self.sensitivity_name

    def rotate_sensitivity(self) -> str:
        self.sensitivity_idx = (self.sensitivity_idx + 1) % len(SENSITIVITY_LEVELS)
        self.sticky_banner = f"SENSITIVITY: {self.sensitivity_name.upper()}"
        self.sticky_banner_timer = 1.6
        return self.sensitivity_name

    def tick(self, dt: float) -> None:
        if self.splash_remaining > 0.0:
            self.splash_remaining = max(0.0, self.splash_remaining - dt)
        if self.sticky_banner_timer > 0.0:
            self.sticky_banner_timer = max(0.0, self.sticky_banner_timer - dt)
            if self.sticky_banner_timer == 0.0:
                self.sticky_banner = ""
        if self.sticky_reset_timer > 0.0:
            self.sticky_reset_timer = max(0.0, self.sticky_reset_timer - dt)
            if self.sticky_reset_timer == 0.0:
                self.sticky_reset_reason = ""


class DetectionThread:
    """Background thread for MediaPipe hand detection on newest frame only."""

    def __init__(self, detector: HandDetector) -> None:
        self.detector = detector
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._result_queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._detect_ms: float = 0.0

    def start(self) -> None:
        """Start the detection thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._detection_loop, daemon=True)
        self._thread.start()

    def _detection_loop(self) -> None:
        """Background thread: continuously run detection on newest frame."""
        while not self._stop_event.is_set():
            try:
                frame, timestamp_sec, timestamp_ms = self._frame_queue.get(timeout=0.01)
            except queue.Empty:
                continue

            start_time = time.perf_counter()
            if hasattr(self.detector, "running_mode") and self.detector.running_mode == "VIDEO":
                detections = self.detector.detect(
                    frame,
                    timestamp_ms=timestamp_ms,
                    timestamp_sec=timestamp_sec,
                )
            else:
                detections = self.detector.detect(frame, timestamp_sec=timestamp_sec)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            self._detect_ms = elapsed_ms

            # Keep only the latest result
            try:
                self._result_queue.put_nowait(detections)
            except queue.Full:
                try:
                    self._result_queue.get_nowait()
                except queue.Empty:
                    pass
                self._result_queue.put_nowait(detections)

    def submit_frame(self, frame: np.ndarray, timestamp_sec: float, timestamp_ms: int) -> bool:
        """Submit a frame for detection (non-blocking, keeps only latest)."""
        try:
            self._frame_queue.put_nowait((frame, timestamp_sec, timestamp_ms))
            return True
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
            self._frame_queue.put_nowait((frame, timestamp_sec, timestamp_ms))
            return True

    def get_detections(self) -> tuple[bool, list[HandDetection]]:
        """Get the latest detection results (non-blocking)."""
        try:
            detections = self._result_queue.get_nowait()
            return True, detections
        except queue.Empty:
            return False, []

    def get_detect_ms(self) -> float:
        """Get the last detection time in milliseconds."""
        return self._detect_ms

    def stop(self) -> None:
        """Stop the detection thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class ThreadedWebcamCapture:
    """Threaded webcam capture with minimal latency (CAP_PROP_BUFFERSIZE=1)."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        fourcc: str = "MJPG",
        buffer_size: int = 1,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self.buffer_size = buffer_size

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._opened = False
        self._capture_failed = False
        self.error_message: str = ""
        self.max_failure_sec: float = 2.5

    def start(self) -> bool:
        """Open camera and start capture thread."""
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            print(f"ERROR: Could not open webcam (index={self.camera_index}).")
            return False

        # Configure camera for low latency
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        # Critical: set buffer size to 1 to minimize latency
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)

        self._capture_failed = False
        self.error_message = ""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        self._opened = True
        return True

    def _capture_loop(self) -> None:
        """Background thread: continuously read frames and keep only the latest."""
        failure_start: Optional[float] = None
        while not self._stop_event.is_set():
            if self._cap is None:
                self._capture_failed = True
                self.error_message = "Camera device handle is closed."
                break
            ret, frame = self._cap.read()
            if not ret or frame is None:
                now = time.monotonic()
                if failure_start is None:
                    failure_start = now
                elif now - failure_start >= self.max_failure_sec:
                    self._capture_failed = True
                    self.error_message = "Camera read failed repeatedly."
                    break
                time.sleep(0.01)
                continue
            failure_start = None
            # Discard old frames, keep only the latest
            try:
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
                self._frame_queue.put_nowait(frame)

    def read(self, timeout: float = 0.0) -> tuple[bool, Optional[np.ndarray]]:
        """Get the latest frame (optionally waiting briefly for the next frame)."""
        try:
            if timeout > 0.0:
                frame = self._frame_queue.get(timeout=timeout)
            else:
                frame = self._frame_queue.get_nowait()
            return True, frame
        except queue.Empty:
            return False, None

    def stop(self) -> None:
        """Stop capture thread and release camera."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
        self._opened = False

    def is_opened(self) -> bool:
        return self._opened

    @property
    def has_failed(self) -> bool:
        return self._capture_failed


def _draw_dashed_circle(
    frame: np.ndarray,
    center: tuple[float, float],
    radius: float,
    color: tuple[int, int, int],
    segments: int = 24,
) -> None:
    cx, cy = center
    r = max(6, int(round(radius)))
    step = math.tau / max(segments, 8)
    for i in range(0, segments, 2):
        a0 = i * step
        a1 = (i + 1.15) * step
        p0 = (int(round(cx + r * math.cos(a0))), int(round(cy + r * math.sin(a0))))
        p1 = (int(round(cx + r * math.cos(a1))), int(round(cy + r * math.sin(a1))))
        cv2.line(frame, p0, p1, color, 2, cv2.LINE_AA)


def draw_circle_feedback(
    frame: np.ndarray,
    hand_states: list[HandGestureState],
) -> None:
    """Draw fingertip tracking dot, trail, and preview circle directly on the feed."""
    for st in hand_states:
        trail = st.circle_trajectory
        if len(trail) >= 2:
            n = len(trail)
            for idx in range(1, n):
                ratio = idx / n
                col = (
                    int(round(40 + 60 * ratio)),
                    int(round(140 + 95 * ratio)),
                    255,
                )
                thickness = 2 if ratio < 0.6 else 3
                p0 = (int(round(trail[idx - 1][0])), int(round(trail[idx - 1][1])))
                p1 = (int(round(trail[idx][0])), int(round(trail[idx][1])))
                cv2.line(frame, p0, p1, col, thickness, cv2.LINE_AA)

        if st.circle_preview is not None and st.circle_progress >= 0.15:
            pcx, pcy, pr = st.circle_preview
            _draw_dashed_circle(frame, (pcx, pcy), pr, (80, 215, 255))

        tx, ty = int(round(st.index_tip[0])), int(round(st.index_tip[1]))
        if (
            st.confirmed_gesture == GestureType.POINT
            or st.raw_gesture == GestureType.POINT
            or st.spell == MysticSpell.SLING_RING
        ):
            cv2.circle(frame, (tx, ty), 8, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (tx, ty), 4, (180, 250, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (tx, ty), 4, (140, 180, 220), -1, cv2.LINE_AA)


def process_frame(
    frame: np.ndarray,
    detector: HandDetector,
    recognizer: GestureRecognizer,
    effects: EffectsManager,
    dt: float,
    mirror: bool = True,
    show_debug: bool = False,
    show_effects: bool = True,
    timestamp_sec: Optional[float] = None,
    timestamp_ms: Optional[int] = None,
    timestamp: Optional[float] = None,
    detection_thread: Optional["DetectionThread"] = None,
    ui_state: Optional[AppUIState] = None,
) -> tuple[np.ndarray, list[HandDetection], list[HandGestureState]]:
    """Run one full pipeline step: mirror -> detect/smooth -> gestures -> effects."""
    working = cv2.flip(frame, 1) if mirror else frame.copy()
    eff_ts_sec = (
        timestamp_sec
        if timestamp_sec is not None
        else (
            timestamp
            if timestamp is not None
            else (timestamp_ms / 1000.0 if timestamp_ms is not None else None)
        )
    )

    # Use detection thread if available (for MediaPipe VIDEO mode)
    if detection_thread is not None and hasattr(detector, "running_mode") and detector.running_mode == "VIDEO":
        detection_thread.submit_frame(working, eff_ts_sec, timestamp_ms or int(eff_ts_sec * 1000))
        has_results, detections = detection_thread.get_detections()
        if not has_results:
            detections = []
        if ui_state is not None:
            ui_state.detect_ms = detection_thread.get_detect_ms()
    else:
        # Fallback to synchronous detection (YOLO or MediaPipe IMAGE mode)
        if timestamp_ms is not None and hasattr(detector, "running_mode"):
            detections = detector.detect(
                working,
                timestamp_ms=timestamp_ms,
                timestamp_sec=eff_ts_sec,
            )
        else:
            detections = detector.detect(working, timestamp_sec=eff_ts_sec)

    hand_states, events = recognizer.update(detections, timestamp=eff_ts_sec)

    if show_effects:
        effects.update(dt=dt, hand_states=hand_states, events=events)
        output = effects.render(working)
    else:
        output = working

    draw_circle_feedback(output, hand_states)

    if show_debug:
        for det in detections:
            draw_hand_annotations(
                output,
                keypoints_xy=det.keypoints,
                box_conf=det.confidence,
                box_xyxy=np.array(det.bbox) if det.bbox is not None else None,
                keypoint_confs=det.keypoint_confs,
                show_kpt_details=True,
            )
            pcx, pcy = int(round(det.palm_center[0])), int(round(det.palm_center[1]))
            cv2.circle(output, (pcx, pcy), 5, (255, 255, 255), -1, cv2.LINE_AA)
            if det.handedness:
                cv2.putText(
                    output,
                    f"{det.handedness}",
                    (pcx + 8, pcy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 240, 160),
                    1,
                    cv2.LINE_AA,
                )

    return output, detections, hand_states


def _determine_status_banner(
    hand_states: list[HandGestureState],
    portal_active: bool,
    ui: AppUIState,
) -> tuple[str, float]:
    """Select the clearest on-screen circle/portal status message and progress."""
    if ui.sticky_banner:
        return ui.sticky_banner, 1.0 if "PORTAL" in ui.sticky_banner or "CIRCLE" in ui.sticky_banner else 0.0

    best_progress = 0.0
    if hand_states:
        best_state = max(hand_states, key=lambda s: s.circle_progress)
        best_progress = best_state.circle_progress
        if best_state.circle_status in ("CIRCLE DETECTED", "PORTAL OPENED"):
            return best_state.circle_status, best_progress
        if best_progress >= 0.15 or best_state.circle_status in ("KEEP GOING", "HOLD POINT TO CONTINUE"):
            return best_state.circle_status, best_progress
        if portal_active:
            return "PORTAL OPENED", 1.0
        return best_state.circle_status, best_progress

    if portal_active:
        return "PORTAL OPENED", 1.0
    return "DRAW A CIRCLE", 0.0


def draw_hud(
    frame: np.ndarray,
    fps: float,
    hand_states: list[HandGestureState],
    ui: Optional[AppUIState] = None,
    calibrator: Optional[HandCalibrator] = None,
    portal_active: bool = False,
) -> None:
    """Draw FPS, gesture state, circle progress, reset reason, and shortcut bar."""
    ui = ui or AppUIState()
    h, w = frame.shape[:2]

    # Top HUD bar
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}  |  SENS: {ui.sensitivity_name.upper()}",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 230, 255),
        2,
        cv2.LINE_AA,
    )

    # Detection time readout in debug mode
    if ui.show_debug and ui.detect_ms > 0:
        cv2.putText(
            frame,
            f"DETECT: {ui.detect_ms:.1f}ms",
            (14, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 100),
            1,
            cv2.LINE_AA,
        )

    if hand_states:
        active_st = hand_states[0]
        spell_name = SPELL_DISPLAY_NAMES.get(active_st.spell, active_st.spell.value)
        spell_pct = int(round(active_st.spell_confidence * 100))
        summary = f"SPELL: {spell_name} ({spell_pct}%)  |  Hands: {len(hand_states)}"
    else:
        summary = "SPELL: NO SPELL (No hand detected)"
    spell_col = (
        (110, 255, 160)
        if hand_states and hand_states[0].spell not in (MysticSpell.NONE, MysticSpell.FIST)
        else (255, 220, 140)
    )
    cv2.putText(
        frame,
        summary,
        (14, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        spell_col,
        2 if hand_states and hand_states[0].spell != MysticSpell.NONE else 1,
        cv2.LINE_AA,
    )

    # Circle status + progress percentage bar
    banner, progress = _determine_status_banner(hand_states, portal_active, ui)
    pct = int(round(max(0.0, min(1.0, progress)) * 100))
    status_color = (90, 255, 140) if banner in ("CIRCLE DETECTED", "PORTAL OPENED") else (80, 210, 255)
    cv2.putText(
        frame,
        f"{banner} ({pct}%)",
        (14, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA,
    )

    bar_x, bar_y, bar_w, bar_h = 14, 94, 220, 10
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    fill_w = int(round(bar_w * max(0.0, min(1.0, progress))))
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), status_color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (180, 180, 180), 1)

    if ui.sticky_reset_reason:
        cv2.putText(
            frame,
            f"Reset: {ui.sticky_reset_reason}",
            (14, 124),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (90, 140, 255),
            1,
            cv2.LINE_AA,
        )

    # Calibration overlay
    if calibrator is not None:
        if calibrator.active:
            cal_pct = int(round(calibrator.progress * 100))
            cv2.putText(
                frame,
                f"CALIBRATING HAND... {cal_pct}% (Hold hand steady)",
                (14, 152),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (120, 255, 255),
                2,
                cv2.LINE_AA,
            )
        elif calibrator.summary_text:
            cv2.putText(
                frame,
                calibrator.summary_text,
                (14, 152),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (160, 240, 180),
                1,
                cv2.LINE_AA,
            )

    # Toggle status top-right
    flags_text = f"FX:{'ON' if ui.show_effects else 'OFF'} DBG:{'ON' if ui.show_debug else 'OFF'} TST:{'ON' if ui.show_test_panel else 'OFF'}"
    cv2.putText(
        frame,
        flags_text,
        (max(14, w - 235), 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 230, 255),
        1,
        cv2.LINE_AA,
    )

    if ui.show_test_panel and ui.splash_remaining <= 0.0:
        merged_scores: dict[MysticSpell, float] = {sp: 0.0 for sp in SIX_SPELLS}
        active_sp = MysticSpell.NONE
        raw_gest = "NONE"
        circle_reason = ui.sticky_reset_reason or ""
        for st in hand_states:
            for sp, sc in st.spell_scores.items():
                if sc > merged_scores.get(sp, 0.0):
                    merged_scores[sp] = sc
            if st.spell != MysticSpell.NONE and active_sp == MysticSpell.NONE:
                active_sp = st.spell
            if st.raw_gesture.value != "NONE" and raw_gest == "NONE":
                raw_gest = st.raw_gesture.value
            if st.circle_reset_reason and not circle_reason:
                circle_reason = st.circle_reset_reason
        _draw_spell_test_panel(
            frame,
            merged_scores,
            active_sp,
            raw_gesture=raw_gest,
            circle_reason=circle_reason,
        )

    # Compact gesture guide overlay (if toggled or startup splash active)
    if ui.show_guide and ui.splash_remaining <= 0.0:
        _draw_gesture_guide_box(frame)

    # Bottom keyboard shortcuts bar
    cv2.rectangle(frame, (0, h - 28), (w, h), (15, 15, 20), -1)
    shortcuts = "Q:Quit  D:Debug  E:FX  T:TestScores  C:Calib  R:Reset  S/+/-:Sens  H:Guide"
    cv2.putText(
        frame,
        shortcuts,
        (10, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (210, 225, 240),
        1,
        cv2.LINE_AA,
    )


def _draw_spell_test_panel(
    frame: np.ndarray,
    scores: dict[MysticSpell, float],
    active_spell: MysticSpell,
    raw_gesture: str = "NONE",
    circle_reason: str = "",
) -> None:
    """Diagnostic panel showing the 5 active mystic seals, confirmed spell, raw gesture, and circle hint."""
    h, w = frame.shape[:2]
    active_five = (
        MysticSpell.WARD_SEAL,
        MysticSpell.MIRROR_DIMENSION,
        MysticSpell.SLING_RING,
        MysticSpell.ASTRAL_PROJECTION,
        MysticSpell.ELDRITCH_SHIELD,
    )
    box_w, box_h = 290, 196
    x0, y0 = max(10, w - box_w - 10), 42
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (12, 16, 26), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0.0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (60, 190, 255), 1)

    cv2.putText(
        frame,
        "MYSTIC SEAL DIAGNOSTICS",
        (x0 + 10, y0 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (90, 225, 255),
        1,
        cv2.LINE_AA,
    )

    short_labels = {
        MysticSpell.WARD_SEAL: "WARD SEAL",
        MysticSpell.MIRROR_DIMENSION: "MIRROR DIMENSION",
        MysticSpell.SLING_RING: "SLING RING",
        MysticSpell.ASTRAL_PROJECTION: "ASTRAL PROJECTION",
        MysticSpell.ELDRITCH_SHIELD: "ELDRITCH SHIELD",
    }

    for idx, sp in enumerate(active_five):
        conf = max(0.0, min(1.0, float(scores.get(sp, 0.0))))
        row_y = y0 + 42 + idx * 22
        is_winner = sp == active_spell
        txt_col = (110, 255, 160) if is_winner else (220, 230, 245)
        cv2.putText(
            frame,
            f"{short_labels[sp]:<17} {int(round(conf * 100)):3d}%",
            (x0 + 10, row_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            txt_col,
            1,
            cv2.LINE_AA,
        )
        bar_x, bar_y, bar_w, bar_h = x0 + 196, row_y - 9, 80, 8
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 55, 65), -1)
        fw = int(round(bar_w * conf))
        if fw > 0:
            bar_col = (90, 255, 150) if is_winner else (50, 180, 255)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fw, bar_y + bar_h), bar_col, -1)

    cv2.putText(
        frame,
        f"Confirmed: {active_spell.value} | Raw: {raw_gesture}",
        (x0 + 10, y0 + 158),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (190, 235, 255),
        1,
        cv2.LINE_AA,
    )
    reason_line = f"Circle: {circle_reason[:34]}" if circle_reason else "Circle: OK"
    cv2.putText(
        frame,
        reason_line,
        (x0 + 10, y0 + 178),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (120, 185, 255) if circle_reason else (140, 230, 160),
        1,
        cv2.LINE_AA,
    )


def _draw_gesture_guide_box(frame: np.ndarray) -> None:
    lines = [
        "MYSTIC SEALS GUIDE:",
        "  1. WARD SEAL          -> Defensive Barrier",
        "  2. MIRROR DIMENSION   -> 2-Hand Prism",
        "  3. SLING RING + CIRC  -> Portal",
        "  4. ASTRAL PROJECTION  -> Astral Aura",
        "  5. ELDRITCH SHIELD    -> Mandala Shield",
        "  FIST                  -> Dispel All",
    ]
    x0, y0 = 14, 172
    box_w, box_h = 345, 160
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (12, 16, 28), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0.0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (50, 175, 255), 1)
    for i, text in enumerate(lines):
        col = (80, 215, 255) if i == 0 else (235, 240, 250)
        cv2.putText(
            frame,
            text,
            (x0 + 10, y0 + 22 + i * 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            col,
            1,
            cv2.LINE_AA,
        )


def draw_startup_screen(frame: np.ndarray, remaining_sec: float) -> None:
    """Render DOCTOR STRANGE startup title and gesture guide overlay."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (8, 10, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0.0, frame)

    cv2.circle(frame, (w // 2, h // 2 - 75), 54, (40, 165, 255), 2, cv2.LINE_AA)
    cv2.circle(frame, (w // 2, h // 2 - 75), 42, (110, 220, 255), 1, cv2.LINE_AA)

    title = "DOCTOR STRANGE"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.35, 3)
    cv2.putText(
        frame,
        title,
        ((w - tw) // 2, h // 2 - 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.35,
        (70, 200, 255),
        3,
        cv2.LINE_AA,
    )

    subtitle = "YOLO Hand Gesture Magic"
    (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
    cv2.putText(
        frame,
        subtitle,
        ((w - sw) // 2, h // 2 - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 235, 255),
        1,
        cv2.LINE_AA,
    )

    guide = [
        "OPEN PALM: Mandala Shield   |   PINCH: Energy String",
        "POINT & DRAW CIRCLE: Portal |   FIST: Close Effects",
        f"Press SPACE to start now (auto-starts in {remaining_sec:.1f}s)",
    ]
    for i, line in enumerate(guide):
        (lw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        col = (120, 240, 255) if i == 2 else (210, 225, 245)
        cv2.putText(
            frame,
            line,
            ((w - lw) // 2, h // 2 + 25 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            col,
            1,
            cv2.LINE_AA,
        )


def handle_keypress(
    key: int,
    ui: AppUIState,
    recognizer: GestureRecognizer,
    calibrator: HandCalibrator,
    effects: EffectsManager,
) -> bool:
    """Process a cv2.waitKey character code; returns False when user requests exit."""
    if key in (ord("q"), ord("Q"), 27):
        return False

    if key in (32, 13):  # SPACE or ENTER dismisses startup splash
        ui.splash_remaining = 0.0
        return True

    if key in (ord("d"), ord("D")):
        ui.show_debug = not ui.show_debug
        ui.sticky_banner = f"DEBUG: {'ON' if ui.show_debug else 'OFF'}"
        ui.sticky_banner_timer = 1.2
    elif key in (ord("e"), ord("E")):
        ui.show_effects = not ui.show_effects
        if not ui.show_effects:
            effects.particles.particles.clear()
        ui.sticky_banner = f"EFFECTS: {'ON' if ui.show_effects else 'OFF'}"
        ui.sticky_banner_timer = 1.2
    elif key in (ord("h"), ord("H")):
        ui.show_guide = not ui.show_guide
    elif key in (ord("t"), ord("T")):
        ui.show_test_panel = not ui.show_test_panel
        ui.sticky_banner = f"TEST SCORES: {'ON' if ui.show_test_panel else 'OFF'}"
        ui.sticky_banner_timer = 1.2
    elif key in (ord("c"), ord("C")):
        ui.splash_remaining = 0.0
        calibrator.start()
    elif key in (ord("r"), ord("R")):
        calibrator.reset()
        ui.sensitivity_idx = 1
        recognizer.set_circle_config(
            CircleConfig.from_sensitivity(ui.sensitivity_name, palm_scale_factor=1.0)
        )
        ui.sticky_banner = "CALIBRATION RESET"
        ui.sticky_banner_timer = 1.5
    elif key in (ord("s"), ord("S")):
        name = ui.rotate_sensitivity()
        recognizer.set_circle_config(
            CircleConfig.from_sensitivity(name, palm_scale_factor=calibrator.palm_scale_factor)
        )
    elif key in (ord("+"), ord("=")):
        name = ui.cycle_sensitivity(+1)
        recognizer.set_circle_config(
            CircleConfig.from_sensitivity(name, palm_scale_factor=calibrator.palm_scale_factor)
        )
    elif key in (ord("-"), ord("_")):
        name = ui.cycle_sensitivity(-1)
        recognizer.set_circle_config(
            CircleConfig.from_sensitivity(name, palm_scale_factor=calibrator.palm_scale_factor)
        )
    return True


def run_app(
    model_path: Optional[str | Path] = None,
    camera_index: int = 0,
    conf: float = 0.35,
    debounce_frames: int = 4,
    ema_alpha: float = 0.58,  # Kept for backward compatibility
    sensitivity: str = "balanced",
    show_debug: bool = False,
    show_effects: bool = True,
    show_splash: bool = True,
    show_test_panel: bool = False,
    calibrated_model_path: Optional[str | Path] = None,
    use_calibrated_model: bool = True,
    backend: str = "mediapipe",  # Changed default from "yolo" to "mediapipe"
) -> bool:
    """Launch webcam loop for Doctor Strange Hand Gesture Magic. Press 'q' to exit."""
    backend_key = backend.lower().strip()
    try:
        detector = create_detector(
            backend=backend_key,
            model_path=model_path,
            conf=conf,
            ema_alpha=ema_alpha,
            running_mode="VIDEO" if backend_key == "mediapipe" else "IMAGE",
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return False

    default_cal = (
        "calibration_data/mediapipe_model.npz"
        if backend_key == "mediapipe"
        else "calibration_data/mystic_model.npz"
    )
    cal_model = None
    if use_calibrated_model:
        cal_path = Path(default_cal if calibrated_model_path is None else calibrated_model_path)
        if cal_path.is_file():
            cal_model = CalibratedPoseModel.load(cal_path)
            print(f"Loaded calibrated {backend_key} gesture model: {cal_path}")

    print(f"Active detector backend: {backend_key.upper()}")

    sens_idx = SENSITIVITY_LEVELS.index(sensitivity) if sensitivity in SENSITIVITY_LEVELS else 1
    ui = AppUIState(
        show_debug=show_debug,
        show_effects=show_effects,
        show_test_panel=show_test_panel,
        sensitivity_idx=sens_idx,
        splash_remaining=3.0 if show_splash else 0.0,
    )
    recognizer = GestureRecognizer(
        debounce_frames=debounce_frames,
        circle_config=CircleConfig.from_sensitivity(ui.sensitivity_name),
        pose_classifier=MysticPoseClassifier(calibrated_model=cal_model),
    )
    effects = EffectsManager()
    calibrator = HandCalibrator()

    # Create detection thread for MediaPipe VIDEO mode (runs detection on newest frame only)
    detection_thread: Optional[DetectionThread] = None
    if backend_key == "mediapipe" and hasattr(detector, "running_mode") and detector.running_mode == "VIDEO":
        detection_thread = DetectionThread(detector)
        detection_thread.start()
        print("MediaPipe detection thread started.")

    # Use threaded webcam capture for low latency
    cap = ThreadedWebcamCapture(
        camera_index=camera_index,
        width=640,
        height=480,
        fps=30,
        fourcc="MJPG",
        buffer_size=1,
    )
    if not cap.start():
        if detection_thread:
            detection_thread.stop()
        return False

    print("Doctor Strange Hand Magic active. Press 'q' to quit.")

    prev_time = time.perf_counter()
    fps_ema = 0.0

    try:
        while True:
            if cap.has_failed:
                print(f"ERROR: {cap.error_message or 'Camera capture failed.'}")
                break
            ret, frame = cap.read(timeout=0.015)
            if not ret or frame is None:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                continue

            now = time.perf_counter()
            dt = min(max(now - prev_time, 1e-4), 0.1)
            prev_time = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else (0.15 * inst_fps + 0.85 * fps_ema)
            ui.tick(dt)

            # Timestamps for detectors
            timestamp_sec = now  # For One Euro Filter
            timestamp_ms = int(now * 1000)  # For MediaPipe VIDEO mode

            output, detections, hand_states = process_frame(
                frame=frame,
                detector=detector,
                recognizer=recognizer,
                effects=effects,
                dt=dt,
                mirror=True,
                show_debug=ui.show_debug,
                show_effects=ui.show_effects,
                timestamp_sec=timestamp_sec,
                timestamp_ms=timestamp_ms,
                detection_thread=detection_thread,
                ui_state=ui,
            )

            if calibrator.update(detections) and calibrator.calibrated:
                recognizer.set_circle_config(
                    CircleConfig.from_sensitivity(
                        ui.sensitivity_name,
                        palm_scale_factor=calibrator.palm_scale_factor,
                    )
                )

            # Capture circle-detected / portal-opened banners and reset reasons
            for st in hand_states:
                if any(ev.event_type == GestureEventType.CIRCLE_COMPLETE for ev in st.events):
                    ui.sticky_banner = "PORTAL OPENED"
                    ui.sticky_banner_timer = 1.8
                    ui.sticky_reset_reason = ""
                    ui.sticky_reset_timer = 0.0
                elif st.circle_reset_reason:
                    ui.sticky_reset_reason = st.circle_reset_reason
                    ui.sticky_reset_timer = 1.5

            draw_hud(
                output,
                fps=fps_ema,
                hand_states=hand_states,
                ui=ui,
                calibrator=calibrator,
                portal_active=effects.has_active_portal(),
            )
            if ui.splash_remaining > 0.0:
                draw_startup_screen(output, ui.splash_remaining)

            cv2.imshow("Doctor Strange - Hand Gesture Magic", output)
            key = cv2.waitKey(1) & 0xFF
            if key != 255 and not handle_keypress(key, ui, recognizer, calibrator, effects):
                break
    finally:
        if detection_thread:
            detection_thread.stop()
        cap.stop()
        cv2.destroyAllWindows()
        if hasattr(detector, "close"):
            detector.close()
        print("Camera released and windows closed.")

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Doctor Strange YOLO Hand Gesture Magic")
    parser.add_argument(
        "--mode",
        default="magic",
        choices=["magic", "tracking", "test-model"],
        help="Application mode: magic (gesture magic), tracking (hand tracking viz), test-model (YOLO test)",
    )
    parser.add_argument(
        "--backend",
        default="mediapipe",  # Changed default from "yolo" to "mediapipe"
        choices=DETECTOR_BACKENDS,
        help="Hand landmark detector backend (default: mediapipe)",
    )
    parser.add_argument("--model", default=None, help="Path to detector weights/task model")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--debounce", type=int, default=4, help="Gesture debounce frames (3-5)")
    parser.add_argument("--ema", type=float, default=0.58, help="EMA smoothing factor (0-1] (legacy)")
    parser.add_argument(
        "--sensitivity",
        default="balanced",
        choices=SENSITIVITY_LEVELS,
        help="Circle detection sensitivity preset",
    )
    parser.add_argument("--debug", action="store_true", help="Overlay 21 hand keypoints and skeleton")
    parser.add_argument("--no-effects", action="store_true", help="Start with visual effects disabled")
    parser.add_argument("--no-splash", action="store_true", help="Skip startup title screen")
    parser.add_argument("--test-mode", action="store_true", help="Show live confidence scores for all 6 gestures")
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Start with full 21-keypoint + keypoint-confidence + 6-spell diagnostic view",
    )
    parser.add_argument(
        "--calibrated-model",
        default=None,
        help="Optional calibrated pose model (.npz) path",
    )
    parser.add_argument(
        "--no-calibrated-model",
        action="store_true",
        help="Disable loading any calibrated .npz gesture model (use heuristic classifier only)",
    )
    args = parser.parse_args()

    if args.mode == "tracking":
        # Tracking visualization mode - uses MediaPipe with visualizer
        ok = run_tracking_demo(
            camera_index=args.camera,
            model_path=args.model or "assets/hand_landmarker.task",
            conf=args.conf,
            ema_alpha=args.ema,
            max_det=2,
            running_mode="VIDEO",
        )
    elif args.mode == "test-model":
        # YOLO model test mode
        from test_model import run_model_test
        ok = run_model_test(
            model_path=args.model or "best.pt",
            camera_index=args.camera,
            conf=args.conf,
        )
    else:
        # Magic mode (default)
        diag = bool(args.diagnostic)
        ok = run_app(
            model_path=args.model,
            camera_index=args.camera,
            conf=args.conf,
            debounce_frames=args.debounce,
            ema_alpha=args.ema,
            sensitivity=args.sensitivity,
            show_debug=args.debug or diag,
            show_effects=not args.no_effects,
            show_splash=not (args.no_splash or diag),
            show_test_panel=args.test_mode or diag,
            calibrated_model_path=args.calibrated_model,
            use_calibrated_model=not args.no_calibrated_model,
            backend=args.backend,
        )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()