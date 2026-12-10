"""Main entry point for Doctor Strange YOLO Hand Gesture Magic."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from detector import HandDetection, HandDetector
from effects import EffectsManager
from gestures import GestureRecognizer, HandGestureState
from test_model import draw_hand_annotations


def process_frame(
    frame: np.ndarray,
    detector: HandDetector,
    recognizer: GestureRecognizer,
    effects: EffectsManager,
    dt: float,
    mirror: bool = True,
    show_debug: bool = False,
) -> tuple[np.ndarray, list[HandDetection], list[HandGestureState]]:
    """Run one full pipeline step: mirror -> detect/smooth -> gestures -> effects."""
    working = cv2.flip(frame, 1) if mirror else frame.copy()
    detections = detector.detect(working)
    hand_states, events = recognizer.update(detections)
    effects.update(dt=dt, hand_states=hand_states, events=events)
    output = effects.render(working)

    if show_debug:
        for det in detections:
            draw_hand_annotations(
                output,
                keypoints_xy=det.keypoints,
                box_conf=det.confidence,
                box_xyxy=np.array(det.bbox) if det.bbox is not None else None,
            )
            pcx, pcy = int(round(det.palm_center[0])), int(round(det.palm_center[1]))
            cv2.circle(output, (pcx, pcy), 5, (255, 255, 255), -1, cv2.LINE_AA)
        for st in hand_states:
            if len(st.circle_trajectory) >= 2:
                pts = np.array(st.circle_trajectory, dtype=np.int32)
                cv2.polylines(output, [pts], False, (0, 200, 255), 2, cv2.LINE_AA)

    return output, detections, hand_states


def draw_hud(
    frame: np.ndarray,
    fps: float,
    hand_states: list[HandGestureState],
) -> None:
    """Draw FPS and active gesture status onto the frame."""
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 230, 255),
        2,
        cv2.LINE_AA,
    )
    if hand_states:
        summary = " | ".join(
            f"H{st.hand_id}: {st.confirmed_gesture.value}" for st in hand_states
        )
        cv2.putText(
            frame,
            summary,
            (14, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 220, 140),
            2,
            cv2.LINE_AA,
        )


def run_app(
    model_path: str | Path = "best.pt",
    camera_index: int = 0,
    conf: float = 0.35,
    debounce_frames: int = 4,
    ema_alpha: float = 0.45,
    show_debug: bool = False,
) -> bool:
    """Launch webcam loop for Doctor Strange Hand Gesture Magic. Press 'q' to exit."""
    try:
        detector = HandDetector(model_path=model_path, conf=conf, ema_alpha=ema_alpha)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        return False

    recognizer = GestureRecognizer(debounce_frames=debounce_frames)
    effects = EffectsManager()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"ERROR: Could not open webcam (index={camera_index}).")
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("Doctor Strange Hand Magic active. Press 'q' to quit.")

    prev_time = time.perf_counter()
    fps_ema = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to capture webcam frame.")
                break

            now = time.perf_counter()
            dt = min(max(now - prev_time, 1e-4), 0.1)
            prev_time = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else (0.15 * inst_fps + 0.85 * fps_ema)

            output, _, hand_states = process_frame(
                frame=frame,
                detector=detector,
                recognizer=recognizer,
                effects=effects,
                dt=dt,
                mirror=True,
                show_debug=show_debug,
            )
            draw_hud(output, fps=fps_ema, hand_states=hand_states)

            cv2.imshow("Doctor Strange - Hand Gesture Magic", output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released and windows closed.")

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Doctor Strange YOLO Hand Gesture Magic")
    parser.add_argument("--model", default="best.pt", help="Path to trained YOLO pose model (default: best.pt)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--debounce", type=int, default=4, help="Gesture debounce frames (3-5)")
    parser.add_argument("--ema", type=float, default=0.45, help="EMA smoothing factor (0-1]")
    parser.add_argument("--debug", action="store_true", help="Overlay 21 hand keypoints and skeleton")
    args = parser.parse_args()

    ok = run_app(
        model_path=args.model,
        camera_index=args.camera,
        conf=args.conf,
        debounce_frames=args.debounce,
        ema_alpha=args.ema,
        show_debug=args.debug,
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
