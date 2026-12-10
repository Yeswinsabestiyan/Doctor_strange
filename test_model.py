"""Standalone webcam test script for trained YOLO11n-pose hand model (best.pt)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

# Standard 21-landmark hand skeleton connections (Ultralytics hand-keypoints.yaml)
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
    # Palm bridge
    (5, 9), (9, 13), (13, 17),
)


FINGERTIP_LABELS: dict[int, str] = {
    4: "T",
    8: "I",
    12: "M",
    16: "R",
    20: "P",
}


def draw_hand_annotations(
    frame: np.ndarray,
    keypoints_xy: np.ndarray,
    box_conf: Optional[float] = None,
    box_xyxy: Optional[np.ndarray] = None,
    keypoint_confs: Optional[np.ndarray] = None,
    kpt_conf_threshold: float = 0.2,
    show_kpt_details: bool = False,
) -> np.ndarray:
    """Draw 21 hand keypoints, skeleton links, optional bbox, and keypoint diagnostics."""
    if keypoints_xy.shape[0] < 21:
        return frame

    valid_pts: dict[int, tuple[int, int]] = {}
    for idx in range(21):
        x, y = float(keypoints_xy[idx, 0]), float(keypoints_xy[idx, 1])
        if x <= 0.0 and y <= 0.0:
            continue
        if keypoint_confs is not None and idx < len(keypoint_confs):
            if float(keypoint_confs[idx]) < kpt_conf_threshold and not show_kpt_details:
                continue
        valid_pts[idx] = (int(round(x)), int(round(y)))

    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx in valid_pts and end_idx in valid_pts:
            cv2.line(frame, valid_pts[start_idx], valid_pts[end_idx], (0, 200, 255), 2, cv2.LINE_AA)

    for idx, pt in valid_pts.items():
        if keypoint_confs is not None and idx < len(keypoint_confs):
            kc = float(keypoint_confs[idx])
            color = (0, 255, 100) if kc >= 0.7 else ((0, 210, 255) if kc >= 0.4 else (60, 60, 255))
        else:
            color = (0, 255, 0) if idx in (0, 4, 8, 12, 16, 20) else (255, 160, 0)
        radius = 5 if idx in (0, 4, 8, 12, 16, 20) else 4
        cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)

        if show_kpt_details and idx in FINGERTIP_LABELS:
            tip_tag = FINGERTIP_LABELS[idx]
            if keypoint_confs is not None and idx < len(keypoint_confs):
                txt = f"{tip_tag}({pt[0]},{pt[1]}):{float(keypoint_confs[idx]):.2f}"
            else:
                txt = f"{tip_tag}({pt[0]},{pt[1]})"
            cv2.putText(
                frame,
                txt,
                (pt[0] + 6, max(14, pt[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                color,
                1,
                cv2.LINE_AA,
            )

    if box_xyxy is not None and len(box_xyxy) == 4:
        x1, y1, x2, y2 = (int(round(v)) for v in box_xyxy)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 128), 2)
        if box_conf is not None:
            label = f"hand {box_conf:.2f}"
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 128),
                2,
                cv2.LINE_AA,
            )
    elif box_conf is not None and 0 in valid_pts:
        wx, wy = valid_pts[0]
        cv2.putText(
            frame,
            f"hand {box_conf:.2f}",
            (wx, max(20, wy - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 128),
            2,
            cv2.LINE_AA,
        )

    return frame


def run_model_test(
    model_path: str | Path = "best.pt",
    camera_index: int = 0,
    conf: float = 0.25,
) -> bool:
    """Load trained YOLO pose model and run live webcam inference. Press 'q' to quit."""
    weights = Path(model_path)
    if not weights.is_file():
        print(f"ERROR: Trained weights not found at '{weights.resolve()}'.")
        print("Train the model using doctor_strange_hand_training.ipynb and place best.pt here.")
        return False

    model = YOLO(str(weights))

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"ERROR: Could not open webcam (index={camera_index}).")
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("Model test running. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            results = model.predict(frame, conf=conf, verbose=False)

            if results:
                res = results[0]
                if res.keypoints is not None and len(res.keypoints.xy) > 0:
                    kpts_xy = res.keypoints.xy.cpu().numpy()
                    kpts_conf = (
                        res.keypoints.conf.cpu().numpy()
                        if res.keypoints.conf is not None
                        else None
                    )
                    boxes_xyxy = (
                        res.boxes.xyxy.cpu().numpy()
                        if res.boxes is not None and len(res.boxes.xyxy) > 0
                        else None
                    )
                    boxes_conf = (
                        res.boxes.conf.cpu().numpy()
                        if res.boxes is not None and len(res.boxes.conf) > 0
                        else None
                    )

                    for idx in range(kpts_xy.shape[0]):
                        draw_hand_annotations(
                            frame,
                            keypoints_xy=kpts_xy[idx],
                            box_conf=float(boxes_conf[idx]) if boxes_conf is not None and idx < len(boxes_conf) else None,
                            box_xyxy=boxes_xyxy[idx] if boxes_xyxy is not None and idx < len(boxes_xyxy) else None,
                            keypoint_confs=kpts_conf[idx] if kpts_conf is not None and idx < len(kpts_conf) else None,
                        )

            cv2.imshow("Doctor Strange - Model Test", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released and windows closed.")

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Test trained hand keypoint YOLO model on webcam.")
    parser.add_argument("--model", default="best.pt", help="Path to trained YOLO pose weights (default: best.pt)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    args = parser.parse_args()

    ok = run_model_test(model_path=args.model, camera_index=args.camera, conf=args.conf)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
