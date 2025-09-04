import time
from typing import Optional

import cv2

from src.config import build_config
from src.alerts import AudioAlerter
from src.vision.tracker import FaceMeshTracker, MP_AVAILABLE
from src.vision.detector import DrowsinessDetector


def draw_overlay(frame, ear, mar, state, cfg):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.putText(frame, f"EAR: {ear:.3f}  MAR: {mar:.3f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
    status = []
    if state.is_eye_closed:
        status.append(f"Eyes: {state.eye_closed_seconds:.1f}s")
    if state.is_yawning:
        status.append(f"Yawn: {state.yawn_seconds:.1f}s")
    label = " | ".join(status) if status else "Awake"
    color = (0, 0, 255) if (state.eye_closed_seconds >= cfg.close_seconds or state.yawn_seconds >= cfg.yawn_seconds) else (0, 255, 0)
    cv2.putText(frame, label, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    cfg = build_config()

    if not MP_AVAILABLE:
        raise SystemExit("MediaPipe not available. On macOS ARM, try Python 3.10 and pip install mediapipe==0.10.14 or use prebuilt wheels.")

    cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        raise SystemExit("Cannot open camera")

    tracker = FaceMeshTracker(max_num_faces=1)
    detector = DrowsinessDetector(cfg.ear_threshold, cfg.mar_threshold, cfg.close_seconds, cfg.yawn_seconds)
    alerter = AudioAlerter() if not cfg.no_audio else None

    last_alert_time: Optional[float] = None
    cooldown = cfg.cooldown_seconds
    frame_interval = (1.0 / cfg.max_fps) if cfg.max_fps else 0.0

    try:
        while True:
            start = time.time()
            ok, frame = cap.read()
            if not ok:
                break

            landmarks = tracker.process(frame)
            if landmarks is not None:
                state = detector.update(landmarks)
                draw_overlay(frame, state.ear, state.mar, state, cfg)

                should_alert = (state.eye_closed_seconds >= cfg.close_seconds) or (state.yawn_seconds >= cfg.yawn_seconds)
                now = time.time()
                if should_alert and (last_alert_time is None or now - last_alert_time >= cooldown):
                    if alerter is not None:
                        alerter.play()
                    last_alert_time = now
            else:
                cv2.putText(frame, "No face", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

            cv2.imshow("Drowsiness Detection", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                break

            # Throttle FPS if requested
            elapsed = time.time() - start
            if frame_interval > 0 and elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()


if __name__ == "__main__":
    main()
