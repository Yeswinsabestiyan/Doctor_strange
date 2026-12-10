"""Real-hand webcam calibration, training, and held-out validation workflow."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from detector import (
    DETECTOR_BACKENDS,
    HandDetection,
    compute_palm_center,
    compute_palm_size,
    create_detector,
)
from gestures import GestureRecognizer
from pose_classifier import (
    SIX_SPELLS,
    SPELL_DISPLAY_NAMES,
    TRAINABLE_LABELS,
    CalibratedPoseModel,
    MysticPoseClassifier,
    MysticSpell,
    extract_frame_feature_vector,
)
from test_model import draw_hand_annotations

DEFAULT_DATA_DIR = Path("calibration_data")
DEFAULT_TRAIN_PATH = DEFAULT_DATA_DIR / "train_samples.jsonl"
DEFAULT_VAL_PATH = DEFAULT_DATA_DIR / "val_samples.jsonl"
DEFAULT_MODEL_PATH = DEFAULT_DATA_DIR / "mystic_model.npz"

LABEL_KEY_ORDER: tuple[MysticSpell, ...] = (
    MysticSpell.NONE,
    *SIX_SPELLS,
)


def serialize_sample(label: MysticSpell, detections: Sequence[HandDetection], timestamp: float) -> dict[str, Any]:
    """Serialize one real-hand webcam frame's YOLO detections into JSON-safe dict."""
    hands_payload = []
    for det in detections:
        hands_payload.append(
            {
                "hand_id": int(det.hand_id),
                "confidence": float(det.confidence),
                "palm_size": float(det.palm_size),
                "palm_center": [float(det.palm_center[0]), float(det.palm_center[1])],
                "keypoints": np.asarray(det.keypoints, dtype=np.float32).tolist(),
                "raw_keypoints": np.asarray(det.raw_keypoints, dtype=np.float32).tolist(),
                "keypoint_confs": (
                    np.asarray(det.keypoint_confs, dtype=np.float32).tolist()
                    if det.keypoint_confs is not None
                    else None
                ),
                "handedness": det.handedness,
                "handedness_score": float(det.handedness_score) if det.handedness_score is not None else None,
            }
        )
    return {
        "timestamp": float(timestamp),
        "label": label.value,
        "hands": hands_payload,
    }


def deserialize_detections(sample: dict[str, Any]) -> list[HandDetection]:
    """Reconstruct HandDetection objects from a recorded JSON sample."""
    dets: list[HandDetection] = []
    for idx, h in enumerate(sample.get("hands", [])):
        kpts = np.asarray(h["keypoints"], dtype=np.float32)
        if kpts.shape != (21, 2):
            continue
        raw_kpts = np.asarray(h.get("raw_keypoints", h["keypoints"]), dtype=np.float32)
        kpt_confs = (
            np.asarray(h["keypoint_confs"], dtype=np.float32)
            if h.get("keypoint_confs") is not None
            else None
        )
        ps = float(h.get("palm_size") or compute_palm_size(kpts))
        pc = tuple(float(v) for v in h.get("palm_center", compute_palm_center(kpts)))
        dets.append(
            HandDetection(
                hand_id=int(h.get("hand_id", idx)),
                keypoints=kpts,
                raw_keypoints=raw_kpts,
                confidence=float(h.get("confidence", 1.0)),
                palm_center=(pc[0], pc[1]),
                palm_size=ps,
                keypoint_confs=kpt_confs,
                handedness=h.get("handedness"),
                handedness_score=float(h["handedness_score"]) if h.get("handedness_score") is not None else None,
            )
        )
    return dets


def load_samples(path: str | Path) -> list[dict[str, Any]]:
    """Load recorded real-hand samples from a JSONL file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Sample file not found: {p}")
    samples: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                samples.append(json.loads(text))
    return samples


def save_samples(path: str | Path, samples: Sequence[dict[str, Any]]) -> Path:
    """Save recorded real-hand samples to a JSONL file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for item in samples:
            fh.write(json.dumps(item) + "\n")
    return p


def train_from_samples(
    data_path: str | Path = DEFAULT_TRAIN_PATH,
    model_out_path: str | Path = DEFAULT_MODEL_PATH,
) -> tuple[CalibratedPoseModel, dict[str, Any]]:
    """Fit CalibratedPoseModel from real-hand recorded JSONL samples."""
    samples = load_samples(data_path)
    X_rows: list[np.ndarray] = []
    y_labels: list[str] = []

    for item in samples:
        label = MysticSpell(item["label"])
        dets = deserialize_detections(item)
        # Skip empty no-hand frames for active spell labels, keep for NONE if desired
        if not dets and label != MysticSpell.NONE:
            continue
        if not dets:
            continue
        if label == MysticSpell.MIRROR_DIMENSION and len(dets) < 2:
            continue
        vec = extract_frame_feature_vector(dets)
        X_rows.append(vec)
        y_labels.append(label.value)

    if len(X_rows) < 6 or len(set(y_labels)) < 2:
        raise ValueError(
            f"Need valid real-hand samples across >=2 gestures to train (found {len(X_rows)} samples, "
            f"classes={sorted(set(y_labels))})."
        )

    X = np.stack(X_rows, axis=0)
    model = CalibratedPoseModel.fit(X, y_labels)
    model.save(model_out_path)

    # Report training fit distribution
    counts = dict(Counter(y_labels))
    correct = 0
    for vec, lbl in zip(X_rows, y_labels):
        probs = model.predict_proba(vec)
        pred = max(probs.items(), key=lambda kv: kv[1])[0].value
        if pred == lbl:
            correct += 1

    summary = {
        "samples_used": len(X_rows),
        "class_counts": counts,
        "train_fit_accuracy": correct / len(X_rows),
        "model_path": str(model_out_path),
    }
    return model, summary


@dataclass
class ValidationReport:
    total_samples: int
    overall_accuracy: float
    per_gesture_accuracy: dict[str, float]
    confusion: dict[str, dict[str, int]]
    false_detection_rate: float
    stability_pct: float
    classifier_ms_per_frame: float


def evaluate_validation_samples(
    val_samples: Sequence[dict[str, Any]],
    classifier: MysticPoseClassifier,
    debounce_frames: int = 4,
) -> ValidationReport:
    """Evaluate per-gesture accuracy, confusion, false detections, stability, and speed."""
    if not val_samples:
        raise ValueError("Validation sample list is empty.")

    labels_order = [lbl.value for lbl in TRAINABLE_LABELS]
    confusion: dict[str, dict[str, int]] = {
        gt: {pred: 0 for pred in labels_order} for gt in labels_order
    }
    gt_counts: Counter[str] = Counter()
    gt_correct: Counter[str] = Counter()
    none_total = 0
    none_false_spells = 0

    t0 = time.perf_counter()
    raw_preds: list[tuple[str, str]] = []
    for item in val_samples:
        gt = MysticSpell(item["label"])
        dets = deserialize_detections(item)
        res, _ = classifier.classify_frame(dets)
        pred = res.spell
        if pred == MysticSpell.FIST:
            pred = MysticSpell.NONE
        raw_preds.append((gt.value, pred.value))
        gt_counts[gt.value] += 1
        if pred.value == gt.value:
            gt_correct[gt.value] += 1
        if gt == MysticSpell.NONE:
            none_total += 1
            if pred != MysticSpell.NONE:
                none_false_spells += 1
        confusion.setdefault(gt.value, {p: 0 for p in labels_order})
        confusion[gt.value][pred.value] = confusion[gt.value].get(pred.value, 0) + 1
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / len(val_samples)

    # Measure temporal stability when consecutive frames pass through GestureRecognizer
    rec = GestureRecognizer(debounce_frames=debounce_frames, pose_classifier=classifier)
    prev_gt: Optional[str] = None
    prev_confirmed: Optional[MysticSpell] = None
    same_label_transitions = 0
    same_label_flips = 0
    for item in val_samples:
        gt = item["label"]
        dets = deserialize_detections(item)
        if gt != prev_gt:
            rec.reset()
            prev_confirmed = None
            prev_gt = gt
        rec.update(dets, timestamp=float(item.get("timestamp", 0.0)))
        curr = rec.active_spell
        if prev_confirmed is not None:
            same_label_transitions += 1
            if curr != prev_confirmed:
                same_label_flips += 1
        prev_confirmed = curr

    stability_pct = (
        100.0 * (1.0 - (same_label_flips / same_label_transitions))
        if same_label_transitions > 0
        else 100.0
    )

    per_gesture_acc = {
        lbl: (gt_correct[lbl] / gt_counts[lbl]) if gt_counts[lbl] > 0 else 0.0
        for lbl in labels_order
        if gt_counts[lbl] > 0
    }
    total_correct = sum(gt_correct.values())

    return ValidationReport(
        total_samples=len(val_samples),
        overall_accuracy=total_correct / len(val_samples),
        per_gesture_accuracy=per_gesture_acc,
        confusion=confusion,
        false_detection_rate=(none_false_spells / none_total) if none_total > 0 else 0.0,
        stability_pct=stability_pct,
        classifier_ms_per_frame=elapsed_ms,
    )


def format_validation_report(report: ValidationReport) -> str:
    """Format ValidationReport as a readable terminal summary."""
    lines = [
        f"Validation Samples: {report.total_samples}",
        f"Overall Accuracy:   {report.overall_accuracy * 100:.1f}%",
        f"False Detections:   {report.false_detection_rate * 100:.1f}% (NONE misclassified as spell)",
        f"Stability (hold):   {report.stability_pct:.1f}%",
        f"Classifier Speed:   {report.classifier_ms_per_frame:.3f} ms/frame",
        "",
        "Per-Gesture Accuracy:",
    ]
    for lbl, acc in report.per_gesture_accuracy.items():
        lines.append(f"  {lbl:<22} {acc * 100:5.1f}%")

    lines.append("")
    lines.append("Confusion Matrix (rows=actual, cols=predicted non-zero):")
    active_labels = [lbl for lbl, row in report.confusion.items() if sum(row.values()) > 0]
    for gt in active_labels:
        non_zero = {k: v for k, v in report.confusion[gt].items() if v > 0}
        lines.append(f"  {gt:<22} -> {non_zero}")
    return "\n".join(lines)


def record_samples(
    output_path: str | Path = DEFAULT_TRAIN_PATH,
    model_path: Optional[str | Path] = None,
    camera_index: int = 0,
    append: bool = True,
    backend: str = "yolo",
) -> bool:
    """Interactive webcam recorder for collecting real-hand labeled keypoint samples."""
    try:
        detector = create_detector(
            backend=backend,
            model_path=model_path,
            conf=0.35,
            ema_alpha=0.58,
            running_mode="VIDEO" if backend == "mediapipe" else "IMAGE",
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return False

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"ERROR: Could not open webcam (index={camera_index}).")
        return False
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    samples: list[dict[str, Any]] = []
    if append and Path(output_path).is_file():
        samples = load_samples(output_path)

    counts = Counter(item["label"] for item in samples)
    active_idx = 1  # Start on WARD_SEAL
    recording = False
    prev_t = time.perf_counter()
    fps_ema = 0.0

    print(f"Real-hand calibration recorder -> {output_path}")
    print("Keys: 0-6 select gesture | SPACE toggle record | BACKSPACE undo 10 | Q save & quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read webcam frame.")
                break

            now = time.perf_counter()
            dt = max(now - prev_t, 1e-4)
            prev_t = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.15 / dt + 0.85 * fps_ema)

            mirrored = cv2.flip(frame, 1)
            detections = detector.detect(mirrored)
            active_label = LABEL_KEY_ORDER[active_idx]

            if recording:
                can_save = len(detections) > 0 or active_label == MysticSpell.NONE
                if active_label == MysticSpell.MIRROR_DIMENSION and len(detections) < 2:
                    can_save = False
                if can_save:
                    samples.append(serialize_sample(active_label, detections, now))
                    counts[active_label.value] += 1

            for det in detections:
                draw_hand_annotations(
                    mirrored,
                    keypoints_xy=det.keypoints,
                    box_conf=det.confidence,
                    box_xyxy=np.array(det.bbox) if det.bbox is not None else None,
                    keypoint_confs=det.keypoint_confs,
                    show_kpt_details=True,
                )

            rec_col = (60, 60, 255) if recording else (80, 220, 255)
            rec_state = "RECORDING" if recording else "PAUSED (SPACE to record)"
            cv2.putText(
                mirrored,
                f"TARGET [{active_idx}]: {SPELL_DISPLAY_NAMES[active_label]}  |  {rec_state}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                rec_col,
                2,
                cv2.LINE_AA,
            )
            if active_label == MysticSpell.MIRROR_DIMENSION and len(detections) < 2:
                cv2.putText(
                    mirrored,
                    "Need BOTH hands visible for Mirror Dimension!",
                    (12, 54),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (60, 120, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Show counts per label
            y = 82
            for idx, lbl in enumerate(LABEL_KEY_ORDER):
                col = (100, 255, 160) if idx == active_idx else (210, 225, 240)
                cv2.putText(
                    mirrored,
                    f"[{idx}] {lbl.value:<20} {counts[lbl.value]:4d}",
                    (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    col,
                    1,
                    cv2.LINE_AA,
                )
                y += 19

            cv2.putText(
                mirrored,
                f"FPS:{fps_ema:.1f} | Keys: 0-6:Pose  SPACE:Rec  N:Next  Bksp:Undo10  Q:Save&Quit",
                (10, 470),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.41,
                (220, 235, 250),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("Doctor Strange - Real-Hand Calibration Recorder", mirrored)
            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty("Doctor Strange - Real-Hand Calibration Recorder", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("q"), ord("Q")):
                break
            elif key == 32:  # SPACE
                recording = not recording
            elif key in (ord("n"), ord("N")):
                recording = False
                active_idx = (active_idx + 1) % len(LABEL_KEY_ORDER)
            elif key == 8:  # BACKSPACE: undo last 10 of active label
                removed = 0
                for idx in range(len(samples) - 1, -1, -1):
                    if samples[idx]["label"] == active_label.value:
                        samples.pop(idx)
                        counts[active_label.value] = max(0, counts[active_label.value] - 1)
                        removed += 1
                        if removed >= 10:
                            break
            elif ord("0") <= key <= ord("6"):
                recording = False
                active_idx = key - ord("0")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if hasattr(detector, "close"):
            detector.close()
        if samples:
            saved = save_samples(output_path, samples)
            print(f"Saved {len(samples)} real-hand samples to {saved}")

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Doctor Strange Real-Hand Calibration & Validation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Record real-hand labeled webcam samples")
    p_rec.add_argument("--backend", default="yolo", choices=DETECTOR_BACKENDS, help="Landmark detector backend")
    p_rec.add_argument("--out", default=None, help="Output JSONL path")
    p_rec.add_argument("--val", action="store_true", help="Record into separate validation JSONL")
    p_rec.add_argument("--model", default=None, help="Detector weights/task model path")
    p_rec.add_argument("--camera", type=int, default=0, help="Webcam index")
    p_rec.add_argument("--overwrite", action="store_true", help="Overwrite existing file instead of appending")

    p_train = sub.add_parser("train", help="Train lightweight calibrated classifier from recorded samples")
    p_train.add_argument("--backend", default="yolo", choices=DETECTOR_BACKENDS, help="Landmark detector backend")
    p_train.add_argument("--data", default=None, help="Recorded training JSONL path")
    p_train.add_argument("--out", default=None, help="Output calibrated .npz model")

    p_val = sub.add_parser("validate", help="Validate classifier on held-out real-hand recordings")
    p_val.add_argument("--backend", default="yolo", choices=DETECTOR_BACKENDS, help="Landmark detector backend")
    p_val.add_argument("--val", default=None, help="Held-out validation JSONL path")
    p_val.add_argument("--model", default=None, help="Calibrated .npz model path")
    p_val.add_argument("--baseline", action="store_true", help="Evaluate geometric baseline instead of calibrated model")

    args = parser.parse_args()
    is_mp = args.backend == "mediapipe"
    default_train = DEFAULT_DATA_DIR / ("mediapipe_train_samples.jsonl" if is_mp else "train_samples.jsonl")
    default_val = DEFAULT_DATA_DIR / ("mediapipe_val_samples.jsonl" if is_mp else "val_samples.jsonl")
    default_model = DEFAULT_DATA_DIR / ("mediapipe_model.npz" if is_mp else "mystic_model.npz")

    if args.cmd == "record":
        target = default_val if args.val else (Path(args.out) if args.out else default_train)
        ok = record_samples(
            output_path=target,
            model_path=args.model,
            camera_index=args.camera,
            append=not args.overwrite,
            backend=args.backend,
        )
        raise SystemExit(0 if ok else 1)
    elif args.cmd == "train":
        data_p = Path(args.data) if args.data else default_train
        out_p = Path(args.out) if args.out else default_model
        if not data_p.is_file():
            print(f"ERROR: Training sample file not found: {data_p}")
            print("Record real-hand samples first with:")
            print(f"  .\\.venv\\Scripts\\python.exe calibrate_gestures.py record --backend {args.backend}")
            raise SystemExit(1)
        _, summary = train_from_samples(data_p, out_p)
        print(json.dumps(summary, indent=2))
    elif args.cmd == "validate":
        val_p = Path(args.val) if args.val else default_val
        mod_p = Path(args.model) if args.model else default_model
        if not val_p.is_file():
            print(f"ERROR: Validation sample file not found: {val_p}")
            print("Record a separate held-out validation set first with:")
            print(f"  .\\.venv\\Scripts\\python.exe calibrate_gestures.py record --val --backend {args.backend}")
            raise SystemExit(1)
        val_samples = load_samples(val_p)
        cal_model = None if args.baseline else (
            CalibratedPoseModel.load(mod_p) if mod_p.is_file() else None
        )
        clf = MysticPoseClassifier(calibrated_model=cal_model)
        report = evaluate_validation_samples(val_samples, clf)
        print(format_validation_report(report))


if __name__ == "__main__":
    main()
