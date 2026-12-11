# Doctor Strange Hand Gesture Magic

Real-time hand gesture recognition with Doctor Strange visual effects using MediaPipe Hand Landmarker (default) and YOLO11n-pose.

## Features

- **5 Active Mystic Spells**: Ward Seal, Mirror Dimension, Sling Ring, Astral Projection, Eldritch Shield (plus Fist to dispel)
- **Dual Detection Backends**: MediaPipe Hand Landmarker (default) and YOLO11n-pose (`best.pt`)
- **Adaptive Smoothing**: One Euro Filter with separate settings for classification landmarks and visual effect anchors, plus velocity-predicted tracking
- **Asymmetric Gesture Timing**: ~80–100 ms entry debounce, ~250 ms exit debounce, and EMA-smoothed score selection
- **Circle Detection**: Time-based palm-normalized circle gesture for Sling Ring portals
- **Visual Effects**: Smoothstep fade-in/out, time-based particle spawning, additive Gaussian glow, and ~200 ms dropout grace period

## Installation

```bash
# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

```bash
# Run with MediaPipe backend (default)
python main.py

# Run with YOLO backend (requires best.pt)
python main.py --backend yolo

# Run with custom camera
python main.py --camera 1

# Run MediaPipe tracking visualization demo
python main.py --mode tracking

# Run with live 6-spell confidence panel or full 21-keypoint diagnostic view
python main.py --test-mode
python main.py --diagnostic
```

## Controls (`magic` mode)

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `SPACE` / `ENTER` | Dismiss startup screen |
| `C` | Start hand calibration |
| `R` | Reset calibration and sensitivity |
| `D` | Toggle debug keypoints & skeleton |
| `E` | Toggle visual effects |
| `T` | Toggle live spell confidence panel |
| `H` | Toggle on-screen gesture guide |
| `S` / `+` / `-` | Cycle circle sensitivity (`strict`, `balanced`, `forgiving`) |

## Active Gestures & Spells

| Spell | Description |
|-------|-------------|
| **Ward Seal** | Index and pinky extended upward, middle and ring curled, thumb across curled fingers |
| **Mirror Dimension** | Two hands crossed forming circular finger loops |
| **Sling Ring** | Index and middle extended forward together (draw a circle to open portal) |
| **Astral Projection** | Index and middle extended forward with thumb extended upward |
| **Eldritch Shield** | All five fingers extended and spread, palm facing camera |
| **Dispel (Fist)** | Closed fist cancels active spells |

## Architecture

```
doctor_strange/
├── main.py                 # Main application entry point (--mode magic|tracking|test-model)
├── detector.py             # HandDetector (YOLO) & create_detector factory
├── mediapipe_detector.py   # MediaPipe HandLandmarker backend
├── filters.py              # One Euro Filter for 1D/2D landmark smoothing
├── gestures.py             # Gesture recognition, circle detector, asymmetric debounce
├── pose_classifier.py      # 21-keypoint MysticPoseClassifier (5 active spells)
├── tracking_visualizer.py  # MediaPipe tracking visualization demo
├── calibrate_gestures.py   # Real-hand gesture recording & calibration trainer
├── compare_detectors.py    # Paired YOLO vs MediaPipe evaluation tool
├── test_model.py           # YOLO best.pt webcam test
├── effects/                # Visual effects modules (base, particles, shield, portal, energy_string, spells, manager)
├── tests/                  # Automated unit & integration tests
├── requirements.txt
└── .gitignore
```

## Calibration

- By default, `main.py` uses geometric 21-keypoint rules in `pose_classifier.py` and does **not** require any `.npz` calibration file for MediaPipe.
- Pressing `C` during live operation measures your palm size and tracking stability.
- Any `.npz` file trained on YOLO landmarks (such as `calibration_data/mystic_model.npz`) is **not** assumed compatible with MediaPipe. To train a MediaPipe-specific calibrated model, use `compare_detectors.py train-mp` on paired recordings.
- `.pt`, `.task`, raw `.jsonl` datasets, and `.venv/` are excluded from Git via `.gitignore`.

## Training Custom YOLO Model

See `doctor_strange_hand_training.ipynb` for training YOLO11n-pose on 21 hand keypoints in Google Colab.
