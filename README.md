### Driver Drowsiness Detection (Vision + Sensor Hooks)

A real-time drowsiness detection system using a webcam and MediaPipe Face Mesh to compute eye aspect ratio (EAR) and mouth aspect ratio (MAR). Includes alert sounds and hooks for future wearable/IoT fusion.

### Features
- **Real-time EAR/MAR from Face Mesh**
- **Blink, prolonged eye closure, and yawn cues**
- **Smoothed detection and configurable thresholds**
- **On-screen overlays and audio alert**
- **Extensible hooks for sensor fusion (heart rate, steering, etc.)**

### Requirements
- **Python**: 3.9 or 3.10 recommended
- **OS**: macOS, Linux, or Windows
- **Camera**: grant access on macOS (Privacy & Security → Camera)

Install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Note: If MediaPipe install fails on macOS Apple Silicon, try Python 3.10 and:
```bash
pip install mediapipe==0.10.14
```
If that still fails, use `opencv` detection only as a fallback (to be added) or install prebuilt wheels.

### Run
```bash
python -m src.main --camera 0 --ear-threshold 0.22 --mar-threshold 0.65 --close-seconds 1.0 --yawn-seconds 1.0
```

Common flags:
- **--camera**: camera index (default 0)
- **--ear-threshold**: EAR below this implies closed eyes
- **--mar-threshold**: MAR above this implies yawn
- **--close-seconds**: time eyes must remain closed to trigger alert
- **--yawn-seconds**: time mouth must remain open to trigger alert
- **--no-audio**: disable beep
- **--show-landmarks**: draw face mesh (TBD)
- **--config**: YAML path to override thresholds

Example YAML (`config.yaml`):
```yaml
ear_threshold: 0.21
mar_threshold: 0.70
close_seconds: 1.2
yawn_seconds: 1.0
cooldown_seconds: 3.0
```
Run with:
```bash
python -m src.main --config config.yaml
```

### Notes
- On macOS, allow Terminal/IDE camera access.
- If audio fails, on-screen alert still shows.

### Roadmap
- Sensor fusion with heart rate and steering variability
- Mobile deployment (CoreML / TFLite)
- Driver ID and personalization
