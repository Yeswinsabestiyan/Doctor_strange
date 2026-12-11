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

# Run MediaPipe with live 5-seal confidence + full 21-keypoint diagnostic view
python main.py --backend mediapipe --diagnostic

# Disable calibrated .npz model to force heuristic classifier only
python main.py --backend mediapipe --no-calibrated-model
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

## Mystic Energy String (Point-Drag) & Circle Disambiguation

1. **Point & Drag**: Point with your index finger and drag in a straight line (`displacement > 0.80 * palm_size` and `straightness > 0.70`, hysteresis hide `< 0.45`) to emit a glowing orange/gold energy string from the drag start point to your fingertip, with particles flowing along the line.
2. **Circle Always Wins**: If the circle detector sees a swept arc `>= 120°` or completes a circle (`CIRCLE_COMPLETE`), the string fades out quickly (`0.15 s`) and the Sling Ring portal opens.
3. **Stop Pointing / Hand Loss**: Releasing the point fades the string in `0.30 s` with end sparks; brief hand loss `< 0.25 s` coasts without flicker.

Tunable constants:
- `effects/energy_string.py`: `STRING_MIN_DISPLACEMENT_FACTOR` (`0.80`), `STRING_SHOW_STRAIGHTNESS` (`0.70`), `STRING_HIDE_STRAIGHTNESS` (`0.45`), `STRING_CIRCLE_SUPPRESS_DEG` (`120.0`), `STRING_CIRCLE_FADE_DURATION` (`0.15`), `STRING_STOP_FADE_DURATION` (`0.30`), `STRING_DROPOUT_GRACE` (`0.25`), `STRING_FOLLOW_SPEED` (`22.0`), `STRING_MAX_LENGTH_PX` (`480.0`), `STRING_PARTICLE_INTERVAL` (`0.035`), `STRING_COLOR_*`.
- `effects/portal.py`: `PORTAL_OPEN_SPEED` (`2.4`), `PORTAL_RIPPLE_SPEED` (`1.6`), `PORTAL_STAY_DURATION` (`5.0`), `PORTAL_FOLLOW_SPEED` (`16.0`), `PORTAL_SPAWN_INTERVAL` (`1/30`).
- `effects/spells.py`: `SPELL_FOLLOW_SPEED` (`16.0`), `SPELL_SPAWN_INTERVAL` (`1/30`), `WARD_RADIUS_FACTOR` (`1.45`), `MIRROR_RADIUS_FACTOR` (`1.65`), `ASTRAL_RADIUS_FACTOR` (`1.50`).
- `effects/base.py`: `GLOW_HALF_RES` (`True`), `GLOW_DEFAULT_BLUR_KSIZE` (`(15, 15)`).

Try it live with:
```bash
python main.py --backend mediapipe --diagnostic
```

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
