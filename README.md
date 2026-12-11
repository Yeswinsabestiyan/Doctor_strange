# Doctor Strange Hand Gesture Magic

Real-time hand gesture recognition with magical spell effects using MediaPipe Hands and YOLO11n-pose.

## Features

- **6 Mystic Spells**: Ward Seal, Mirror Dimension, Sling Ring, Astral Projection, Eldritch Shield, Mystical Channeling
- **Real-time Tracking**: MediaPipe Hands (default) or YOLO11n-pose backends
- **Advanced Smoothing**: One Euro Filter for adaptive landmark smoothing
- **Time-based Debounce**: Stable gesture recognition with 0.15s debounce
- **Per-hand Spell State**: Independent spell tracking for left/right hands
- **Circle Detection**: Time-based palm-normalized circle gesture for Sling Ring
- **Visual Effects**: Particle systems, trails, and portal effects
- **Handedness Tracking**: Stable hand identity across frames using MediaPipe handedness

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

# Run with YOLO backend
python main.py --backend yolo

# Run with custom camera
python main.py --camera 1

# Run tracking visualization demo
python main.py --tracking-demo
```

## Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `C` | Start calibration |
| `R` | Reset calibration |
| `D` | Toggle detector backend |
| `S` | Toggle spell effects |
| `T` | Toggle tracking visualization |
| `1-6` | Set sensitivity (1=strict, 3=balanced, 6=forgiving) |

## Gestures & Spells

| Spell | Gesture | Description |
|-------|---------|-------------|
| **Ward Seal** | ☝️🤚 | Index + pinky up, middle + ring curled, thumb tucked |
| **Mirror Dimension** | 🤏🤏 | Two hands making OK signs facing each other |
| **Sling Ring** | ✏️⭕ | Point with index, draw circle in air |
| **Astral Projection** | ☝️👍 | Index + middle extended, thumb up |
| **Eldritch Shield** | 🖐️ | All fingers extended and spread |
| **Mystical Channeling** | 🤘🤙 | Index + pinky extended, ring curled, thumb-middle loop |
| **Dispel (Fist)** | ✊ | Make a fist to cancel all spells |

## Architecture

```
doctor_strange/
├── main.py                 # Main application entry point
├── detector.py             # Hand detector abstraction (MediaPipe/YOLO)
├── mediapipe_detector.py   # MediaPipe Hands implementation
├── filters.py              # One Euro Filter for landmark smoothing
├── gestures.py             # Gesture recognition & debouncing
├── pose_classifier.py      # 21-keypoint pose classification
├── test_model.py           # Model testing utilities
├── tracking_visualizer.py  # Tracking visualization demo
├── effects/
│   ├── base.py             # Base effect classes & smoothstep easing
│   ├── manager.py          # Effect manager with grace periods
│   └── particles.py        # Particle system
├── calibration_data/       # Calibration NPZ files (tracked in git)
├── requirements.txt
└── .gitignore
```

## Calibration

Calibration data is stored in `calibration_data/*.npz` and tracked in git. Run calibration with the `C` key during operation to measure your palm size and tracking stability.

## Training Custom Models

See `colab_train_hand_keypoints.ipynb` for training YOLO11n-pose on custom hand keypoint data (21 keypoints compatible with MediaPipe format).

## Requirements

- Python 3.10+
- OpenCV 4.8+
- MediaPipe 0.10+
- Ultralytics 8.2+ (for YOLO backend)
- NumPy 1.24+

## License

MIT License