"""Synchronized frame recording, YOLO vs MediaPipe comparison, and held-out evaluation."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from calibrate_gestures import (
    LABEL_KEY_ORDER,
    evaluate_validation_samples,
    format_validation_report,
    save_samples,
    serialize_sample,
    train_from_samples,
)
from detector import HandDetection, HandDetector
from mediapipe_detector import MediaPipeHandDetector
from pose_classifier import (
    SPELL_DISPLAY_NAMES,
    CalibratedPoseModel,
    MysticPoseClassifier,
    MysticSpell,
    extract_hand_features,
)
from test_model import draw_hand_annotations

PAIRED_TRAIN_DIR = Path("calibration_data/paired_train")
PAIRED_VAL_DIR = Path("calibration_data/paired_val")
MP_TRAIN_SAMPLES = Path("calibration_data/mediapipe_train_samples.jsonl")
MP_VAL_SAMPLES = Path("calibration_data/mediapipe_val_samples.jsonl")
MP_MODEL_PATH = Path("calibration_data/mediapipe_model.npz")
YOLO_PAIRED_SAMPLES = Path("calibration_data/yolo_paired_train_samples.jsonl")
YOLO_PAIRED_MODEL = Path("calibration_data/yolo_paired_model.npz")


@dataclass
class DetectorMetrics:
    name: str
    total_frames: int
    detected_rate: float
    mirror_two_hand_rate: float
    missing_or_low_conf_rate: float
    avg_jitter_norm: float
    avg_ms: float
    fps: float
    ward_curl_gap: float
    channel_pinky_gap: float
    thumb_sep_astral_minus_sling: float


def load_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Frame manifest not found: {p}")
    rows = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def run_detector_on_manifest(
    manifest_rows: Sequence[dict[str, Any]],
    detector: Any,
    base_dir: Path,
) -> tuple[list[dict[str, Any]], DetectorMetrics]:
    """Run a detector over saved real-hand frames and compute Stage 2 landmark metrics."""
    detector.reset()
    samples: list[dict[str, Any]] = []

    detected_frames = 0
    mirror_total = 0
    mirror_two = 0
    unreliable_frames = 0
    jitters: list[float] = []
    ward_gaps: list[float] = []
    channel_gaps: list[float] = []
    sling_t_pip: list[float] = []
    astral_t_pip: list[float] = []

    prev_raw: np.ndarray | None = None
    prev_label: str | None = None
    total_elapsed = 0.0

    for item in manifest_rows:
        img_path = Path(item["image_path"])
        if not img_path.is_file():
            img_path = base_dir / img_path.name
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        label_str = str(item["label"])
        label = MysticSpell(label_str)
        ts = float(item.get("timestamp", 0.0))

        t0 = time.perf_counter()
        dets: list[HandDetection] = detector.detect(frame)
        total_elapsed += time.perf_counter() - t0

        samples.append(serialize_sample(label, dets, ts))

        if label == MysticSpell.MIRROR_DIMENSION:
            mirror_total += 1
            if len(dets) >= 2:
                mirror_two += 1

        if dets:
            detected_frames += 1
            d0 = dets[0]
            if d0.keypoint_confs is not None and float(np.mean(d0.keypoint_confs)) < 0.55:
                unreliable_frames += 1

            feat = extract_hand_features(d0.keypoints, palm_size=d0.palm_size)
            if feat is not None:
                if label == MysticSpell.WARD_SEAL:
                    ext_avg = 0.5 * (feat.tip_wrist["index"] + feat.tip_wrist["pinky"])
                    curl_avg = 0.5 * (feat.tip_wrist["middle"] + feat.tip_wrist["ring"])
                    ward_gaps.append(ext_avg - curl_avg)
                elif label == MysticSpell.MYSTICAL_CHANNELING:
                    channel_gaps.append(feat.tip_wrist["pinky"] - feat.tip_wrist["ring"])
                elif label == MysticSpell.SLING_RING:
                    sling_t_pip.append(feat.thumb_index_pip)
                elif label == MysticSpell.ASTRAL_PROJECTION:
                    astral_t_pip.append(feat.thumb_index_pip)

            if prev_raw is not None and prev_label == label_str:
                diff = np.linalg.norm(d0.raw_keypoints - prev_raw, axis=1) / max(d0.palm_size, 1.0)
                jitters.append(float(np.mean(diff)))
            prev_raw = d0.raw_keypoints.copy()
            prev_label = label_str
        else:
            unreliable_frames += 1
            prev_raw = None
            prev_label = label_str

    n = max(len(samples), 1)
    avg_ms = (total_elapsed * 1000.0) / n
    thumb_sep = (
        float(np.mean(astral_t_pip) - np.mean(sling_t_pip))
        if astral_t_pip and sling_t_pip
        else 0.0
    )

    metrics = DetectorMetrics(
        name=detector.__class__.__name__,
        total_frames=len(samples),
        detected_rate=detected_frames / n,
        mirror_two_hand_rate=(mirror_two / mirror_total) if mirror_total > 0 else 0.0,
        missing_or_low_conf_rate=unreliable_frames / n,
        avg_jitter_norm=float(np.mean(jitters)) if jitters else 0.0,
        avg_ms=avg_ms,
        fps=1000.0 / max(avg_ms, 1e-3),
        ward_curl_gap=float(np.mean(ward_gaps)) if ward_gaps else 0.0,
        channel_pinky_gap=float(np.mean(channel_gaps)) if channel_gaps else 0.0,
        thumb_sep_astral_minus_sling=thumb_sep,
    )
    return samples, metrics


def format_comparison(yolo_m: DetectorMetrics, mp_m: DetectorMetrics) -> str:
    lines = [
        "=== STAGE 2: DETECTOR COMPARISON ON IDENTICAL SAVED FRAMES ===",
        f"Frames evaluated: {yolo_m.total_frames}",
        f"{'Metric':<38} {'YOLO (best.pt)':>16} {'MediaPipe':>16}",
        "-" * 72,
        f"{'Hand detected rate':<38} {yolo_m.detected_rate*100:>15.1f}% {mp_m.detected_rate*100:>15.1f}%",
        f"{'Mirror 2-hand detection rate':<38} {yolo_m.mirror_two_hand_rate*100:>15.1f}% {mp_m.mirror_two_hand_rate*100:>15.1f}%",
        f"{'Missing/low-conf frame rate':<38} {yolo_m.missing_or_low_conf_rate*100:>15.1f}% {mp_m.missing_or_low_conf_rate*100:>15.1f}%",
        f"{'Ward curl gap (ext - curled)':<38} {yolo_m.ward_curl_gap:>+16.3f} {mp_m.ward_curl_gap:>+16.3f}",
        f"{'Channeling pinky-ring gap':<38} {yolo_m.channel_pinky_gap:>+16.3f} {mp_m.channel_pinky_gap:>+16.3f}",
        f"{'Thumb sep (Astral - Sling pip dist)':<38} {yolo_m.thumb_sep_astral_minus_sling:>+16.3f} {mp_m.thumb_sep_astral_minus_sling:>+16.3f}",
        f"{'Raw landmark jitter (lower=better)':<38} {yolo_m.avg_jitter_norm:>16.4f} {mp_m.avg_jitter_norm:>16.4f}",
        f"{'Inference latency (ms/frame)':<38} {yolo_m.avg_ms:>14.1f}ms {mp_m.avg_ms:>14.1f}ms",
        f"{'Throughput (FPS)':<38} {yolo_m.fps:>16.1f} {mp_m.fps:>16.1f}",
    ]
    return "\n".join(lines)


def record_paired_frames(
    output_dir: Path,
    camera_index: int = 0,
    preview_backend: str = "mediapipe",
) -> bool:
    """Record raw mirrored webcam frames + gesture labels so YOLO & MediaPipe share identical inputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    rows = load_manifest(manifest_path) if manifest_path.is_file() else []
    counts = Counter(r["label"] for r in rows)

    preview_det: Any = (
        MediaPipeHandDetector(running_mode="VIDEO")
        if preview_backend == "mediapipe"
        else HandDetector("best.pt", imgsz=416)
    )

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"ERROR: Could not open webcam (index={camera_index}).")
        return False
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    active_idx = 1
    recording = False
    frame_seq = len(rows)

    print(f"Paired image recorder ({preview_backend} preview) -> {output_dir}")
    print("Keys: 0-6 select label | SPACE toggle record | N next | Q save & quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            now = time.perf_counter()
            mirrored = cv2.flip(frame, 1)
            active_label = LABEL_KEY_ORDER[active_idx]

            # Save clean unannotated frame before drawing preview overlay
            if recording:
                img_name = f"frame_{frame_seq:05d}.jpg"
                img_file = output_dir / img_name
                cv2.imwrite(str(img_file), mirrored)
                rows.append({"image_path": str(img_file), "label": active_label.value, "timestamp": now})
                counts[active_label.value] += 1
                frame_seq += 1

            dets = preview_det.detect(mirrored)
            for det in dets:
                draw_hand_annotations(
                    mirrored,
                    keypoints_xy=det.keypoints,
                    box_conf=det.confidence,
                    keypoint_confs=det.keypoint_confs,
                    show_kpt_details=True,
                )

            rec_col = (60, 60, 255) if recording else (80, 220, 255)
            rec_state = "RECORDING" if recording else "PAUSED (SPACE to record)"
            cv2.putText(
                mirrored,
                f"PAIRED [{active_idx}]: {SPELL_DISPLAY_NAMES[active_label]} | {rec_state}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                rec_col,
                2,
                cv2.LINE_AA,
            )
            y = 58
            for idx, lbl in enumerate(LABEL_KEY_ORDER):
                col = (100, 255, 160) if idx == active_idx else (210, 225, 240)
                cv2.putText(mirrored, f"[{idx}] {lbl.value:<20} {counts[lbl.value]:4d}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)
                y += 18

            cv2.imshow("Doctor Strange - Paired Frame Recorder", mirrored)
            if cv2.getWindowProperty("Doctor Strange - Paired Frame Recorder", cv2.WND_PROP_VISIBLE) < 1:
                break
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key == 32:
                recording = not recording
            elif key in (ord("n"), ord("N")):
                recording = False
                active_idx = (active_idx + 1) % len(LABEL_KEY_ORDER)
            elif ord("0") <= key <= ord("6"):
                recording = False
                active_idx = key - ord("0")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if hasattr(preview_det, "close"):
            preview_det.close()
        if rows:
            with manifest_path.open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
            print(f"Saved {len(rows)} paired frames to {manifest_path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare YOLO vs MediaPipe Hand Landmarker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record-frames", help="Record raw frames + labels for paired YOLO/MediaPipe evaluation")
    p_rec.add_argument("--val", action="store_true", help="Record into paired_val instead of paired_train")
    p_rec.add_argument("--camera", type=int, default=0)
    p_rec.add_argument("--preview", default="mediapipe", choices=("yolo", "mediapipe"))

    p_cmp = sub.add_parser("compare", help="Compare YOLO vs MediaPipe on identical saved frames")
    p_cmp.add_argument("--manifest", default=str(PAIRED_VAL_DIR / "manifest.jsonl"))

    p_train = sub.add_parser("train-mp", help="Extract MediaPipe landmarks from paired_train and train separate model")
    p_train.add_argument("--manifest", default=str(PAIRED_TRAIN_DIR / "manifest.jsonl"))

    p_eval = sub.add_parser("evaluate", help="Evaluate YOLO vs MediaPipe classifiers on held-out paired_val frames")
    p_eval.add_argument("--manifest", default=str(PAIRED_VAL_DIR / "manifest.jsonl"))

    args = parser.parse_args()
    if args.cmd == "record-frames":
        target = PAIRED_VAL_DIR if args.val else PAIRED_TRAIN_DIR
        ok = record_paired_frames(target, camera_index=args.camera, preview_backend=args.preview)
        raise SystemExit(0 if ok else 1)

    if args.cmd in ("compare", "evaluate"):
        manifest_path = Path(args.manifest)
        if not manifest_path.is_file():
            print(f"ERROR: Paired frame manifest not found: {manifest_path}")
            print("Note: existing calibration_data/train_samples.jsonl & val_samples.jsonl store YOLO coordinates only (no raw images).")
            print("Record paired real-hand frames first with:")
            print("  .\\.venv\\Scripts\\python.exe compare_detectors.py record-frames")
            print("  .\\.venv\\Scripts\\python.exe compare_detectors.py record-frames --val")
            raise SystemExit(1)

        rows = load_manifest(manifest_path)
        yolo_det = HandDetector("best.pt", imgsz=416, ema_alpha=0.58)
        mp_det = MediaPipeHandDetector(ema_alpha=0.58, running_mode="IMAGE")
        try:
            yolo_samples, yolo_m = run_detector_on_manifest(rows, yolo_det, manifest_path.parent)
            mp_samples, mp_m = run_detector_on_manifest(rows, mp_det, manifest_path.parent)
        finally:
            mp_det.close()

        print(format_comparison(yolo_m, mp_m))

        if args.cmd == "evaluate":
            save_samples(MP_VAL_SAMPLES, mp_samples)
            yolo_model = (
                CalibratedPoseModel.load(YOLO_PAIRED_MODEL)
                if YOLO_PAIRED_MODEL.is_file()
                else (
                    CalibratedPoseModel.load("calibration_data/mystic_model.npz")
                    if Path("calibration_data/mystic_model.npz").is_file()
                    else None
                )
            )
            mp_model = CalibratedPoseModel.load(MP_MODEL_PATH) if MP_MODEL_PATH.is_file() else None
            print("\n=== STAGE 4: HELD-OUT EVALUATION (YOLO) ===")
            print(format_validation_report(evaluate_validation_samples(yolo_samples, MysticPoseClassifier(calibrated_model=yolo_model))))
            print("\n=== STAGE 4: HELD-OUT EVALUATION (MEDIAPIPE) ===")
            print(format_validation_report(evaluate_validation_samples(mp_samples, MysticPoseClassifier(calibrated_model=mp_model))))

    elif args.cmd == "train-mp":
        manifest_path = Path(args.manifest)
        if not manifest_path.is_file():
            print(f"ERROR: Training frame manifest not found: {manifest_path}")
            print("Record paired training frames first with:")
            print("  .\\.venv\\Scripts\\python.exe compare_detectors.py record-frames")
            raise SystemExit(1)

        rows = load_manifest(manifest_path)
        yolo_det = HandDetector("best.pt", imgsz=416, ema_alpha=0.58)
        mp_det = MediaPipeHandDetector(ema_alpha=0.58, running_mode="IMAGE")
        try:
            yolo_samples, _ = run_detector_on_manifest(rows, yolo_det, manifest_path.parent)
            mp_samples, _ = run_detector_on_manifest(rows, mp_det, manifest_path.parent)
        finally:
            mp_det.close()

        save_samples(YOLO_PAIRED_SAMPLES, yolo_samples)
        save_samples(MP_TRAIN_SAMPLES, mp_samples)
        _, y_sum = train_from_samples(YOLO_PAIRED_SAMPLES, YOLO_PAIRED_MODEL)
        _, m_sum = train_from_samples(MP_TRAIN_SAMPLES, MP_MODEL_PATH)
        print("YOLO paired calibration:", json.dumps(y_sum, indent=2))
        print("MediaPipe calibration:", json.dumps(m_sum, indent=2))


if __name__ == "__main__":
    main()
